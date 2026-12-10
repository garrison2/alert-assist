#include <Arduino.h>
#define RED_PIN 8
#define GREEN_PIN 7
#define BLUE_PIN 2

#define RED 255, 0, 0
#define GREEN 0, 255, 0
#define BLUE 0, 0, 255
#define WHITE 255, 255, 255
#define PURPLE 170, 0, 255

void setup_leds() {
    pinMode(RED_PIN, OUTPUT);
    pinMode(GREEN_PIN, OUTPUT);
    pinMode(BLUE_PIN, OUTPUT);
}

void setColor(int redValue, int greenValue,  int blueValue) {
  analogWrite(RED_PIN, redValue);
  analogWrite(GREEN_PIN,  greenValue);
  analogWrite(BLUE_PIN, blueValue);
}
