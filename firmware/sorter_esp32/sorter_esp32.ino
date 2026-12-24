// Fruit sorter - ESP32 side
// Board: "ESP32 Dev Module" (Arduino-ESP32 core 3.x).  Optional library: ESP32Servo (only if USE_PADDLE_B).
//
// Paddle A = Johnson 12 V 200 RPM geared DC motor on the printed paddle arch (leg 2),
//            driven by a Cytron MD10C (PWM + DIR, 3.3 V logic OK).
//            It is NOT a servo: it has no position sensor. Two printed pegs stop the paddle at
//            45 deg (push) and 90 deg (retracted). The ESP32 drives it briefly into a peg, then
//            holds it there with low PWM.
// Paddle B = optional MG996R/DS3218 servo on a side bracket (set USE_PADDLE_B to true).
//
// Talks to the Raspberry Pi / laptop over USB serial at 115200 baud.
//   ESP32 -> Pi :  "TRIG\n"   fruit reached sensor S1 (under the camera arch) -> take the 3 photos
//   Pi -> ESP32 :  "A\n"      OVER-RIPE -> paddle A pushes it to the far side
//                  "B\n"      RIPE      -> paddle B (if fitted), otherwise runs to the end bin
//                  "N\n"      UNRIPE / unsure -> no paddle, fruit runs off the END
// Grades are queued in order. When S2 sees a fruit, the oldest grade is used.

#define USE_PADDLE_B false
#if USE_PADDLE_B
#include <ESP32Servo.h>
#endif

// ---------- pins ----------
const int PIN_S1      = 27;   // sensor under the camera arch (via PC817 module, LOW = fruit)
const int PIN_S2      = 26;   // sensor ~100 mm before the paddle arch (via PC817 module, LOW = fruit)
const int PIN_A_PWM   = 18;   // MD10C PWM
const int PIN_A_DIR   = 5;    // MD10C DIR
const int PIN_SERVO_B = 19;   // optional servo for paddle B

// ---------- tune these on the real belt ----------
const bool A_DIR_PUSH      = HIGH;   // swap to LOW if the paddle turns the wrong way
const int  PWM_FREQ        = 15000;  // MD10C accepts up to 20 kHz
const int  PWM_BITS        = 8;      // duty 0..255
const int  A_MOVE_DUTY     = 115;    // ~45 %: fast enough, gentle on the pegs
const int  A_HOLD_DUTY     = 80;     // ~30 %: holds the blade against the fruit
const int  A_PARK_DUTY     = 40;     // ~15 %: settles it on the retract peg
const unsigned long A_MOVE_MS  = 160;  // long enough to reach the peg at A_MOVE_DUTY
const unsigned long A_PARK_MS  = 250;
const unsigned long A_DELAY_MS = 500;  // S2 is ~100 mm before the paddle arch: swing out ~50 mm before the fruit arrives (0.1 m/s)
const unsigned long HOLD_MS    = 2000; // paddle stays out while the fruit slides ~140 mm along the blade
const unsigned long DEBOUNCE_MS = 150;
#if USE_PADDLE_B
const int B_RETRACT = 90, B_PUSH = 135;
const unsigned long B_DELAY_MS = 300;
Servo servoB;
#endif

// queue of grades waiting for their fruit to reach S2
char grades[16]; int gHead = 0, gTail = 0;
void pushGrade(char c) { int n = (gTail + 1) % 16; if (n != gHead) { grades[gTail] = c; gTail = n; } }
bool popGrade(char &c) { if (gHead == gTail) return false; c = grades[gHead]; gHead = (gHead + 1) % 16; return true; }

// scheduled actions
enum Act { A_OUT, A_HOLD, A_IN, A_PARK, A_OFF, B_OUT, B_IN };
struct Job { unsigned long at; Act act; };
Job jobs[32]; int nJobs = 0;
void addJob(unsigned long at, Act a) { if (nJobs < 32) jobs[nJobs++] = {at, a}; }

struct Edge { int pin; int last; unsigned long t; };
Edge s1 = {PIN_S1, HIGH, 0}, s2 = {PIN_S2, HIGH, 0};
bool fell(Edge &e) {               // true once when the sensor goes from clear to blocked
  int now = digitalRead(e.pin);
  bool hit = (e.last == HIGH && now == LOW && millis() - e.t > DEBOUNCE_MS);
  if (now != e.last) { e.t = millis(); e.last = now; }
  return hit;
}

void motorA(bool push, int duty) {
  digitalWrite(PIN_A_DIR, push ? A_DIR_PUSH : !A_DIR_PUSH);
  ledcWrite(PIN_A_PWM, duty);
}

void run(Act a) {
  switch (a) {
    case A_OUT:  motorA(true,  A_MOVE_DUTY); break;   // swing out to the 45 deg peg
    case A_HOLD: motorA(true,  A_HOLD_DUTY); break;   // hold against the peg while the fruit slides off
    case A_IN:   motorA(false, A_MOVE_DUTY); break;   // swing back to the 90 deg peg
    case A_PARK: motorA(false, A_PARK_DUTY); break;
    case A_OFF:  ledcWrite(PIN_A_PWM, 0);    break;   // MD10C brakes the motor at 0 % duty
#if USE_PADDLE_B
    case B_OUT:  servoB.write(B_PUSH);    break;
    case B_IN:   servoB.write(B_RETRACT); break;
#else
    default: break;
#endif
  }
}

void scheduleA(unsigned long t0) {
  addJob(t0, A_OUT);
  addJob(t0 + A_MOVE_MS, A_HOLD);
  addJob(t0 + HOLD_MS, A_IN);
  addJob(t0 + HOLD_MS + A_MOVE_MS, A_PARK);
  addJob(t0 + HOLD_MS + A_MOVE_MS + A_PARK_MS, A_OFF);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_S1, INPUT_PULLUP);
  pinMode(PIN_S2, INPUT_PULLUP);
  pinMode(PIN_A_DIR, OUTPUT);
  ledcAttach(PIN_A_PWM, PWM_FREQ, PWM_BITS);
  // start parked on the retract peg
  motorA(false, A_MOVE_DUTY); delay(A_MOVE_MS * 2);
  motorA(false, A_PARK_DUTY); delay(A_PARK_MS);
  ledcWrite(PIN_A_PWM, 0);
#if USE_PADDLE_B
  servoB.setPeriodHertz(50);
  servoB.attach(PIN_SERVO_B, 500, 2500);
  servoB.write(B_RETRACT);
#endif
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'A' || c == 'B' || c == 'N') pushGrade(c);
    if (c == 'T') scheduleA(millis());     // test: type T to swing paddle A once
  }
  if (fell(s1)) Serial.println("TRIG");

  unsigned long now = millis();
  if (fell(s2)) {
    char g;
    if (popGrade(g)) {
      if (g == 'A') scheduleA(now + A_DELAY_MS);
#if USE_PADDLE_B
      if (g == 'B') { addJob(now + B_DELAY_MS, B_OUT); addJob(now + B_DELAY_MS + HOLD_MS, B_IN); }
#endif
    }
  }
  for (int i = 0; i < nJobs; ) {            // run every action whose time has come
    if ((long)(now - jobs[i].at) >= 0) { run(jobs[i].act); jobs[i] = jobs[--nJobs]; }
    else i++;
  }
}
