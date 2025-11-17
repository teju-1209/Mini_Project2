
#!/usr/bin/env python3
import jetson.inference
import jetson.utils
import time
import math
import csv


def get_kp(person, idx):
    if idx >= len(person.Keypoints):
        return None
    kp = person.Keypoints[idx]
    if kp.x < 0 or kp.y < 0:
        return None
    return kp


# Euclidean distance

def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


# Camera + Display

camera = jetson.utils.gstCamera(1280, 720, "/dev/video0")
display = jetson.utils.glDisplay()


# Load pose model

net = jetson.inference.poseNet("resnet18-body", threshold=0.15)

# CSV File

csv_file = open("violations_log.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Time", "People_Count", "Violations", "Min_Distance"])

font = jetson.utils.cudaFont()

print("CSV logging started → violations_log.csv")


# MAIN LOOP

while display.IsOpen():

    # Capture frame
    img, width, height = camera.CaptureRGBA(zeroCopy=True)

    
    # PROCESS FRAME
    
    poses = net.Process(img)   
    centers = []

    
    # Get centers of each person
    
    for person in poses:

        LHIP = get_kp(person, 11)
        RHIP = get_kp(person, 12)

        if LHIP and RHIP:
            cx = (LHIP.x + RHIP.x) / 2
            cy = (LHIP.y + RHIP.y) / 2
        else:
            NOSE = get_kp(person, 0)
            if NOSE:
                cx, cy = NOSE.x, NOSE.y
            else:
                continue

        centers.append((cx, cy))

    # Count people
    people_count = len(centers)
    violations = 0
    min_dist = None

    
    # Distance + Violation Detection
    
    for i in range(len(centers)):
        for j in range(i+1, len(centers)):
            d = euclidean(centers[i], centers[j])

            if min_dist is None or d < min_dist:
                min_dist = d

            if d < 200:   # violate threshold
                violations += 1

    
    # Display Overlay Text
    
    status = f"People: {people_count} | Violations: {violations}"
    font.OverlayText(img, width, height, status, 10, 10, font.White)

    if min_dist is not None:
        dist_text = f"Min Distance: {int(min_dist)} px"
        font.OverlayText(img, width, height, dist_text, 10, 50, font.Green)

    
    # Log CSV
    
    csv_writer.writerow([time.strftime("%H:%M:%S"), people_count, violations, min_dist])

    # Render
    display.RenderOnce(img, width, height)

csv_file.close()
print("CSV Saved.")
