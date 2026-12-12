# Script for live visualization of balloon detecting.
# howtorun.md for run instructions

from .detect_balloon import detect_balloons
from .visualizations import *
from .coordinate_plane import *
from .arm_calibration import *
import cv2

def main(): 
    # video0 is computer webcam, video4 is external camera
    tag_coordinate_list = []
    source = "/dev/video0"
    camera = cv2.VideoCapture(source,cv2.CAP_V4L2)
   # rotation = 90
    # Error if video source cant be opened
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open video source: {source}")
        
    # Store calibration outside the loop
    H = None
    corners = None
    # Detection window size
    cv2.namedWindow("Live ball detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Live ball detection", 1280, 960)
    # Reading frames and displaying detections
    try: 
        while True:
        # Read next frame
            ok, frame = camera.read()
            if not ok: 
                break
            #frame = cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
            # Draw on a copy so the original frame stays unchanged.
            display = frame.copy() 
            # Detect balloons
            detection_list = detect_balloons(frame)
            
            # Visualize balloon and checkerboard detections
            draw_balloons(display, detection_list,H)
            tag_corners,ids, = detect_apriltag(frame)
            draw_apriltag(display,tag_corners,ids,H)

            # Display calibration status
            if H is None:
                status = "Not calibrated - press C"
                color = (0, 0, 255)
                # Detect checkerboard corners
                corners = detect_checkerboard(frame)
                # Display detected checkerboard
                draw_checkerboard(display, corners)
                
            else:
                status = "Calibrated"
                color = (0, 255, 0)

            cv2.putText(
                display,
                status,
                (10, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2
            )

            # Display the live video
            cv2.imshow("Live ball detection", display)

           
            key = cv2.waitKey(1) & 0xFF

            # Detect checkerboard to get pixel to world coords
            if key == ord("c"):
                #Detect checkerboard corners
                new_corners = detect_checkerboard(frame)
                if new_corners is not None:

                    new_H = calculate_homography(new_corners)

                    if new_H is not None:
                        corners = new_corners
                        H = new_H

                        print("Calibration successful")
                    else:
                        print("Homography calculation failed")

                else:
                    print("Checkerboard not detected")

            # Reset calibration
            if key == ord("r"):
                H = None
                corners = None
                print("Calibration reset ")
            if key == ord("t"):
                store_tag_position(tag_corners,H,tag_coordinate_list)

             # q: quit
            if key == ord("q"):
                break
    finally:
        # Free camera and close 
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

