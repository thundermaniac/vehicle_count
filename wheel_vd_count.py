from ultralytics import YOLO
import cv2
import numpy as np
from shapely.geometry import Polygon
import os
import time
from PIL import Image

# Load the YOLOv8 model
model2 = YOLO('/Users/cosai/Downloads/best.pt')
model = YOLO("/Users/cosai/Downloads/ultralytics-main/ultralytics/my_works/yolov8n.pt")


model.predict(classes=[2, 5, 7])

# Open the video file
video_path = "/Users/cosai/Desktop/desk/vlc-record-2023-11-28-15h59m00s-rtsp___10.0.0.108_554-.mp4"
cap = cv2.VideoCapture(video_path)

# Store the track history
track_history = set()

# Define the coordinates of the ROI polygon
roi_coordinates = [(1645, 253), (1633, 253), (1633, 1569), (1645, 1569)]
roi_polygon = Polygon(roi_coordinates)

# Directory to save the cropped vehicle images
save_dir = "/Users/cosai/Desktop/desk/results/roi_crop"

# Create the directory if it doesn't exist
os.makedirs(save_dir, exist_ok=True)

annotated_image=None
q=" "
wheel_count=" "
# Loop through the video frames
fourcc = cv2.VideoWriter_fourcc(*"MJPG")  # Define codec
output_video_path = "/Users/cosai/Desktop/desk/results/annotated_video.avi"
output_video_fps = 25.0  # Define output video FPS

# Get the frame dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create VideoWriter object
out = cv2.VideoWriter(output_video_path, fourcc, output_video_fps, (frame_width, frame_height))

while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # Run YOLOv8 tracking on the frame, persisting tracks between frames
        results = model.track(frame, persist=True)
        if results[0].boxes.id is not None:
            # Get the boxes and track IDs
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.int().cpu().tolist()
            
            

            # Visualize the results on the frame
            org_img = frame.copy()
            frame = results[0].plot()

            # Process each detected object
            # frame_str = str(frame.tostring())  # Convert frame to a string representation
            # if frame_str not in track_history:
            #     track_history[frame_str] = set()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box  # Get the bounding box coordinates
                p1, q1, p2, q2 = x1, y1, x2, y2 

                # Check if the object intersects with the ROI
                if roi_polygon.intersects(Polygon([(p1, q1), (p2, q1), (p2, q2), (p1, q2)])):
                    # Check if the track ID is not in track_history for this frame........
                    if track_id not in track_history:
                        # Add the track ID to the track history for this frame
                        track_history.add(track_id)
                        names2 = model.names
                        for r in results:
                            for c in r.boxes.cls:
                               q=names2[int(c)]
                        
                        

                        # Crop the vehicle from the frame using the bounding box coordinates
                        cropped_vehicle = org_img[q1:q2, p1:p2]
                        results2 = model2(cropped_vehicle,imgsz=320)
                        names = model2.names
                        wheel_id = list(names)[list(names.values()).index('wheel')]
                        wheel_count = results2[0].boxes.cls.tolist().count(wheel_id)
                        annotated_image = results2[0].plot()
                        # cv2.putText(annotated_image, f'Wheel Count: {wheel_count}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        # cv2.imshow("YOLOv8 Inference", annotated_image)
                        
                        
                        
                        
                        # time.sleep(3)
                        # Save the cropped vehicle image to a file
                        # filename = os.path.join(save_dir, f"vehicle_{track_id}.jpg")
                        # cv2.imwrite(filename, cropped_vehicle)

        # Display the annotated frame with tracks
        frame_pil1 = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if annotated_image is not None:
            frame_pil2 = Image.fromarray(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
            frame_pil2=frame_pil2.resize((700,500))
            width1, height1 = frame_pil1.size
            width2, height2 = frame_pil2.size
            position = (width1 - width2, 0)
            
            frame_pil1.paste(frame_pil2,position)
        frame_with_annotations = cv2.cvtColor(np.array(frame_pil1), cv2.COLOR_RGB2BGR)
        cv2.putText(frame_with_annotations, f'vehicle: {q}', (3000 , 631), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 5)
        cv2.putText(frame_with_annotations, f'Wheel Count: {wheel_count}', (3000 , 700), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
        # Write the frame with annotations to the output video
        out.write(frame_with_annotations)

        # Display the annotated frame in a window
        #cv2.imshow("YOLOv8 Tracking", frame_with_annotations)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Release the video capture object and close the display window
cap.release()
out.release() 
cv2.destroyAllWindows()
