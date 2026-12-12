# WORKSHOP-5 LICENSE PLATE DETECTION

## STUDENT DETAILS

- **Name:** SHRIVARSHAN P G
- **Register Number:** 212225240146

---

## AIM

To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## SOFTWARE USED

- Python 3.7 or above
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib
- Jupyter Notebook (Anaconda)
- Haar Cascade File: `haarcascade_russian_plate_number.xml`

---

## ALGORITHM

1. Import necessary libraries such as OpenCV and Matplotlib.
2. Read the input vehicle image.
3. Convert the original image to grayscale for faster computation.
4. Load the Haar Cascade classifier for license plate detection.
5. Detect the license plate using the `detectMultiScale()` function.
6. Draw a rectangle around the detected area.
7. Crop the detected region using NumPy slicing with `(x, y, w, h)` values.
8. Apply median blurring on the cropped region.
9. Replace the original region with the blurred version.
10. Display the final result using Matplotlib.

---

## PROGRAM

```python
import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("car .png")

# Check image
if img is None:
    print("Image not found!")

else:

    # Load number plate cascade
    plate_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_russian_plate_number.xml"
    )

    # Check cascade
    if plate_cascade.empty():
        print("Cascade file not found!")

    else:

        # Create copies
        detected_img = img.copy()
        blurred_img = img.copy()

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Search in lower part of image
        h, w = gray.shape
        start_y = int(h * 0.60)
        roi_gray = gray[start_y:, :]

        # Detect number plate
        plates = plate_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.05,
            minNeighbors=8,
            minSize=(60, 20)
        )

        # Draw and blur only number plate
        for (x, y, pw, ph) in plates:

            ratio = pw / ph

            if 2.0 <= ratio <= 5.5:

                y = y + start_y

                # Draw green rectangle
                cv2.rectangle(
                    detected_img,
                    (x, y),
                    (x + pw, y + ph),
                    (0, 255, 0),
                    3
                )

                # Select number plate region
                roi = blurred_img[y:y+ph, x:x+pw]

                # Apply Gaussian Blur
                blurred_roi = cv2.GaussianBlur(
                    roi, (31, 31), 0
                )

                blurred_img[y:y+ph, x:x+pw] = blurred_roi

        # Convert BGR to RGB
        original = cv2.cvtColor(
            img, cv2.COLOR_BGR2RGB
        )

        detected = cv2.cvtColor(
            detected_img, cv2.COLOR_BGR2RGB
        )

        blurred = cv2.cvtColor(
            blurred_img, cv2.COLOR_BGR2RGB
        )

        # Display three images
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.imshow(original)
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(detected)
        plt.title("Number Plate Detected")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(blurred)
        plt.title("Number Plate Blurred")
        plt.axis("off")

        plt.tight_layout()
        plt.show()
```

---

## OUTPUT

### Output 1 – Input Image

<img width="377" height="536" alt="image" src="https://github.com/user-attachments/assets/8720277b-2b11-4eff-abb8-214c82aa6c97" />



### Output 2 – License Plate Detection

<img width="405" height="532" alt="image" src="https://github.com/user-attachments/assets/fed22040-f956-43fe-8abc-4d7031d7acc0" />


### Output 3 – Blurred License Plate

<img width="357" height="530" alt="image" src="https://github.com/user-attachments/assets/fcd57931-a73a-4211-9e4b-c32c7d626635" />


---

## MODIFICATION DONE

Parameter tuning was performed by adjusting `scaleFactor` and `minNeighbors` values in the `detectMultiScale()` function to improve accuracy and reduce false detections.

Median blur was applied to protect license plate information.

---

## RESULT

The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.

---

## CONCLUSION

This workshop demonstrates how classical computer vision methods like Haar Cascades can be used for real-time applications such as automated toll systems, smart parking, and traffic surveillance. Proper preprocessing and parameter tuning significantly improve detection results.

---
