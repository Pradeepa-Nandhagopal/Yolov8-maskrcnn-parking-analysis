# Mask R-CNN specific detection logic
def is_slot_occupied(slot_coords, car_boxes):
    # `slot_coords` is a list of points defining the polygon
    # `car_boxes` is a list of [x1, y1, x2, y2] bounding boxes
    for box in car_boxes:
        x1_car, y1_car, x2_car, y2_car = box
        # Check if the center of the car box is within the slot polygon
        cx_car = (x1_car + x2_car) / 2
        cy_car = (y1_car + y2_car) / 2
        if cv2.pointPolygonTest(np.array(slot_coords, np.int32), (cx_car, cy_car), False) >= 0:
            return True
    return False

def run_maskrcnn_parking_detection(video_path, output_video_path, parking_slots_def):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load a pre-trained Mask R-CNN model
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
    model.to(device).eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS)) # Use actual video FPS
    if frame_rate == 0: frame_rate = 20 # Fallback for dummy video

    # Setup video writer to save the output video
    # Note: Colab usually runs headless, so direct display might not work like local OpenCV windows.
    # We'll save the output video and then offer to display it.
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), frame_rate, (frame_width, frame_height))

    frame_count = 0
    total_time = 0
    max_frames_to_process = 60 # Process a limited number of frames for demonstration

    print("Starting Mask R-CNN video processing...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_count >= max_frames_to_process:
            break

        start_time = time.time()

        # Resize frame for model input, typically models expect smaller images
        # Here we use original size for consistency with output, but actual inference might resize
        # If you were to resize `frame` for `image`, ensure coordinates are scaled back for drawing.
        # For simplicity, we'll process the original frame size or resize later for model input.
        
        # Convert frame to RGB and then to tensor
        image_input = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Model expects RGB
        image_input = image_input.astype(np.float32) / 255.0 # Normalize to [0, 1]
        image_input = torch.from_numpy(image_input).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            prediction = model(image_input)

        car_boxes = []
        # Filter detections for cars (COCO class ID for car is usually 3)
        # Also filter by score for better results
        scores = prediction[0]['scores'].cpu().numpy()
        labels = prediction[0]['labels'].cpu().numpy()
        boxes = prediction[0]['boxes'].cpu().numpy()

        for i in range(len(labels)):
            if labels[i] == 3 and scores[i] > 0.7: # Car class ID is 3, confidence threshold
                car_boxes.append(boxes[i].astype(int))

        empty_slots_count = 0
        for slot_info in parking_slots_def:
            slot_coords = slot_info["coords"]
            is_occupied = is_slot_occupied(slot_coords, car_boxes)

            if not is_occupied:
                empty_slots_count += 1
                # Draw green lines for empty slots
                for i in range(len(slot_coords)):
                    cv2.line(frame, slot_coords[i], slot_coords[(i + 1) % len(slot_coords)], (0, 255, 0), 2)
            else:
                # Draw red lines for occupied slots
                for i in range(len(slot_coords)):
                    cv2.line(frame, slot_coords[i], slot_coords[(i + 1) % len(slot_coords)], (0, 0, 255), 2)

        # Draw bounding boxes for detected cars
        for bbox in car_boxes:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2) # Blue bounding boxes

        cv2.putText(frame, f'Empty Slots: {empty_slots_count}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)

        end_time = time.time()
        frame_count += 1
        total_time += (end_time - start_time)

    cap.release()
    out.release()

    if frame_count > 0:
        avg_time_per_frame = total_time / frame_count
        print(f"Average time per frame: {avg_time_per_frame:.2f} seconds")
        print(f"Output video saved to {output_video_path}")

        from google.colab.patches import cv2_imshow
        print("Displaying the last processed frame from Mask R-CNN:")
        cv2_imshow(frame) # Display the last frame
    else:
        print("No frames processed by Mask R-CNN.")


# Define parking slots (placeholder - adjust these coordinates for your video)
# These are arbitrary coordinates for demonstration purposes.
# They should represent actual parking spots in your video.
mask_rcnn_parking_slots = [
    {"coords": [(100, 200), (150, 200), (150, 250), (100, 250)]}, # Slot 1
    {"coords": [(160, 200), (210, 200), (210, 250), (160, 250)]}, # Slot 2
    {"coords": [(220, 200), (270, 200), (270, 250), (220, 250)]}, # Slot 3
    {"coords": [(280, 200), (330, 200), (330, 250), (280, 250)]}  # Slot 4
]

# --- Run Mask R-CNN detection ---
print("Running Mask R-CNN detection...")
run_maskrcnn_parking_detection(
    video_path='./parking1.mp4',
    output_video_path='output_maskrcnn_parking.mp4',
    parking_slots_def=mask_rcnn_parking_slots
)
