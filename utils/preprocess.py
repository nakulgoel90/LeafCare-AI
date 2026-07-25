import cv2

def preprocess_image(path):
    image = cv2.imread(path)

    if image is None:
        print("Image not found")
        return None

    
   

    image = cv2.resize(image, (224, 224))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype("float32") / 255.0

    # print(image.min(), image.max())

    return image


# Sirf testing ke liye
if __name__ == "__main__":
    path = input("Enter the path of the image: ")
    processed_image = preprocess_image(path)

    if processed_image is not None:
        cdisplay_image = (processed_image * 255).astype("uint8")
        display_image = cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR)

        cv2.imshow("Processed Image", display_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()