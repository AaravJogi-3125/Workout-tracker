# AI Workout Tracker (Computer Vision)

A real-time, webcam-based fitness tracker built with **Python**, **MediaPipe Pose Landmarker**, and **OpenCV**. It tracks **push-ups**, **squats**, and **planks** with angle-based posture validation to prevent false reps ("anti-cheat" form checks).

## Features

* **Real-Time Pose Estimation:** Uses MediaPipe Pose Landmarker to track key body landmarks live from a standard webcam.
* **Form-Validated Rep Counting:** Calculates joint angles with NumPy to verify proper depth and posture before counting a repetition or hold duration:
  * **Push-ups:** Validates elbow flexion and body alignment.
  * **Squats:** Tracks knee and hip angles to ensure full range of motion.
  * **Planks:** Monitors body alignment to count only valid hold time.
* **One-Click Windows Launchers:** Includes `.bat` launcher scripts (`pushups.bat`, `squats.bat`, `plank.bat`) to start any tracker instantly without typing terminal commands.
* **Local & Lightweight:** Runs entirely offline on CPU—no cloud APIs, subscriptions, or accounts required.

## Tech Stack

* **Python**
* **MediaPipe** (Pose Landmarker)
* **OpenCV** (`opencv-python`)
* **NumPy**

## Quick Start (Windows)

### 1. Download the Repository
Clone the repo or download it as a ZIP:
* Click the green **`<> Code`** button on GitHub → **Download ZIP**.
* Extract the ZIP into a normal folder on your computer.

Or using Git:
```bash
git clone [https://github.com/AaravJogi-3125/Workout-tracker.git](https://github.com/AaravJogi-3125/Workout-tracker.git)
cd Workout-tracker
