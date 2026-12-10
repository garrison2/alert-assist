#include <Arduino.h>
#define RED_PIN LEDR
#define GREEN_PIN LEDG
#define BLUE_PIN LEDB

// #define RED 255, 0, 0
// #define GREEN 0, 255, 0
// #define BLUE 0, 0, 255
// #define WHITE 255, 255, 255
// #define PURPLE 170, 0, 255

#define RED LOW, HIGH, HIGH
#define GREEN HIGH, LOW, HIGH
#define BLUE HIGH, HIGH, LOW

inline void setup_leds() {
  pinMode(RED_PIN, OUTPUT);
  pinMode(GREEN_PIN, OUTPUT);
  pinMode(BLUE_PIN, OUTPUT);
}

inline void setColor(int redValue, int greenValue,  int blueValue) {
    digitalWrite(RED_PIN, redValue);
    digitalWrite(GREEN_PIN, greenValue);
    digitalWrite(BLUE_PIN, blueValue);
//  analogWrite(RED_PIN, redValue);
//  analogWrite(GREEN_PIN,  greenValue);
//  analogWrite(BLUE_PIN, blueValue);
}
