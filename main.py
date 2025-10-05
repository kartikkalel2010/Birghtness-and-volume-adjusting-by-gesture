import cv2
import mediapipe as mp
import numpy as np
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

# MediaPipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

# Initialize webcam
cap = cv2.VideoCapture(0)

# pycaw setup for volume control
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume_ctrl = cast(interface, POINTER(IAudioEndpointVolume))
vol_range = volume_ctrl.GetVolumeRange()
min_vol, max_vol = vol_range[0], vol_range[1]

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture image from camera")
        break
        
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    lmList = []

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((id, cx, cy))
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
    
    # Check thumb (id 4) and index finger (id 8)
    if len(lmList) >= 9:
        # Correctly access thumb tip (id 4) and index finger tip (id 8)
        thumb_tip = next((point for point in lmList if point[0] == 4), None)
        index_tip = next((point for point in lmList if point[0] == 8), None)
        
        if thumb_tip and index_tip:
            x1, y1 = thumb_tip[1], thumb_tip[2]  # Thumb tip
            x2, y2 = index_tip[1], index_tip[2]  # Index finger tip
            
            cv2.circle(img, (x1,y1), 10, (255,0,0), cv2.FILLED)
            cv2.circle(img, (x2,y2), 10, (255,0,0), cv2.FILLED)
            cv2.line(img, (x1,y1), (x2,y2), (255,0,255), 3)
            distance = np.hypot(x2 - x1, y2 - y1)
            
            # Map distance to Volume (assume 30 to 300 px range)
            volume = np.interp(distance, [30, 300], [min_vol, max_vol])
            volume_ctrl.SetMasterVolumeLevel(volume, None)
            
            # Map distance to brightness (0 to 100)
            brightness = np.interp(distance, [30, 300], [0, 100])
            try:
                sbc.set_brightness(int(brightness))
            except Exception as e:
                print(f"Brightness control error: {e}")
                pass

            # Visual feedback
            cv2.putText(img, f'Vol: {int(np.interp(volume, [min_vol, max_vol], [0,100]))}%', (10,70),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0,255,0), 2)
            cv2.putText(img, f'Bri: {int(brightness)}%', (10,120),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0,255,0), 2)

    cv2.imshow("Gesture Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
