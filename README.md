       Social Distancing Detection Using Pose Estimation (Jetson Nano)
       -----------------------------------------------------------------
       
This project implements real-time social distancing monitoring using the NVIDIA Jetson platform. By applying pose estimation (PoseNet) on live camera video, the system detects multiple people, extracts their shoulder coordinates, calculates Euclidean distance, and identifies whether people are violating the minimum distancing rule.

Both on-screen alerts and a CSV log file are generated.

# 🧠 Project Overview
-----------------------

During the COVID-19 pandemic, maintaining safe distance between individuals became essential. In public places like libraries, cafes, malls, and classrooms, automated monitoring systems can help track distancing rules.

#This project uses:
------------------

- NVIDIA Jetson Nano / Xavier / Orin

- Jetson Inference PoseNet (OpenPose-style keypoint detection)

- Euclidean Distance Calculation

- Real-time Video Processing

- CSV Logging of violations

# 🎯 Objectives
----------------

- Detect people in real time using PoseNet.

- Extract left and right shoulder keypoints from each detected person.

- Compute Euclidean distance between all possible pairs.

- Flag violations when distance < threshold (e.g., 200 px).

# Display
----------

1. Total people

2. Number of violations according to closeness between people

3. Minimum distance observed

4. Save data to violations_log.csv.

# 🛠️ System Architecture
--------------------------
1. Capture video stream

Jetson camera or USB webcam is accessed using jetson.utils.gstCamera.

2. Pose Estimation

posenet = jetson.inference.poseNet("resnet18-body")
This model detects 18 human keypoints.

3. Extract shoulder keypoints

Left = ID 5
Right = ID 6
(From COCO keypoint map)

4. Calculate center point of shoulders
center_x = (left.x + right.x) / 2
center_y = (left.y + right.y) / 2

5. Compute pairwise distances

Every person compared with every other person either they are close or not.

6. Display results + save to CSV

# 📦 Project Files
-------------------
| File                    | Description                                          |
| ----------------------- | ---------------------------------------------------- |
| `posenet_test.py`       | Main program (pose estimation + distance detection)  |
| `violations_log.csv`    | Logged results of people count, violations, distance |


# ▶️ How to Run the Project
----------------------------
1. Going to our project directory
cd ~/AI_PROJECTS/Mini_Project2

2. Run the script
python3 posenet_test.py

3. Exit the program
Press:CTRL + C or just close video streaming window

4. we will get "viollations_logs.csv file" loggings output

- open: cat violaions_log.csv

# ✅ What the CSV Contains

- Each row represents one frame of video analysis and includes:

- Time – Timestamp when the frame was processed

- People_Count – Number of people detected by PoseNet

- Violations – Number of distance violations detected

- Min_Distance – The smallest Euclidean distance (in pixels) between any two people

# 🧪 Testing Scenarios 
-----------------------

✔ Two people sitting too close → Violation = 1
✔ Far apart → No violations
✔ One person → No violations
✔ Empty frame with no people → People = 0


# 📊 Sample Result from violations_log.csv
-------------------------------------------

Below is an example output recorded during the experiment:

| 22:10:08, 2, 1, 186.52 |

# 🔍 Interpretation:
---------------------

Time: 22:10:08

People Count: 2

Violations: 1

Minimum Distance: 186.52 px

➡️ This means at that moment, two people were detected, and one social-distancing violation occurred because the minimum measured distance (186 px) was below the safety threshold.

# 👩‍💻 Author
------------

Tejaswini Veeramachaneni
🎓 Data Science Graduate Student
University of Maryland, Baltimore County (UMBC)
📍 Baltimore, Maryland, USA

# 📜 License
--------------

This project was developed as part of academic coursework in the Data Science program at UMBC.
It builds upon open-source Jetson Inference examples provided by NVIDIA.
You may use, modify, and share this project for educational and research purposes only.


























