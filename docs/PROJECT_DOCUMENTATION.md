# Real-Time Sign Language to Speech Converter using AI and Computer Vision

## Project Abstract

This project presents a real-time system that recognizes American Sign Language (ASL) alphabet hand gestures from a webcam feed and converts them into audible speech. The system uses computer vision and deep learning to detect and isolate the signer’s hand, preprocess the region of interest, and classify the gesture using a convolutional neural network (CNN) trained on the ASL Alphabet dataset. The predicted letter is displayed on the screen and synthesized into speech using a text-to-speech (TTS) engine. The solution demonstrates how AI can bridge the communication gap between sign language users and non-signers, enabling more inclusive human–computer interaction.

## Problem Statement

Communication between people with hearing or speech impairments and those unfamiliar with sign language often relies on human interpreters or text-based methods. This dependency can be inconvenient, costly, and not always available in real time. Existing sign language recognition systems are frequently limited to offline processing, fixed datasets, or constrained environments. There is a need for a low-cost, real-time, camera-based system that can accurately recognize sign language gestures and convert them into speech without requiring specialized hardware.

## Objectives

- Design and implement a real-time pipeline that converts ASL alphabet gestures to speech using a standard webcam.
- Detect and track the user’s hand using a robust hand-tracking framework.
- Preprocess video frames and extract a stable region of interest suitable for CNN-based classification.
- Train a CNN model on the ASL Alphabet dataset to recognize 26 letters (A–Z).
- Integrate a text-to-speech engine to vocalize the predicted letters in real time.
- Provide clean, modular Python code and scripts for training, evaluation, and real-time inference.

## System Architecture

The overall architecture follows this pipeline:

1. **Camera Input**: Capture live video frames from a webcam using OpenCV.
2. **Hand Detection and Tracking**: Use MediaPipe Hands to detect hand landmarks and estimate a bounding box around the hand.
3. **Image Preprocessing**: Crop the hand region, convert it to grayscale, resize it to a fixed resolution, and normalize pixel intensities.
4. **CNN Model Prediction**: Feed the preprocessed image into a trained CNN built with TensorFlow/Keras to classify the gesture into one of 26 letters.
5. **Text Output**: Overlay the predicted letter and confidence on the video stream.
6. **Speech Output**: Use a TTS engine (pyttsx3) to convert the predicted letter into speech, with simple logic to avoid repeated speech.

## Methodology

1. **Dataset Preparation**
	- Download the ASL Alphabet dataset from Kaggle and organize it into class-wise folders (A–Z).
	- Use Keras `ImageDataGenerator` to load images from directories, apply data augmentation, and split data into training and validation sets.

2. **Model Design**
	- Design a CNN with the following layers:
	  - Convolutional layers with ReLU activation to learn spatial features from hand images.
	  - MaxPooling layers to reduce spatial dimensions and control overfitting.
	  - A Flatten layer to convert feature maps into a 1D vector.
	  - Dense layers to learn high-level representations.
	  - A final Dense layer with softmax activation to output class probabilities for 26 letters.
	- Compile the model using the Adam optimizer and categorical cross-entropy loss.

3. **Model Training**
	- Train the CNN using the training generator for a predefined number of epochs.
	- Monitor validation accuracy and loss using callbacks such as `ModelCheckpoint` and `EarlyStopping`.
	- Save the best-performing model to the `models` directory.

4. **Model Evaluation**
	- Load the saved model and evaluate it on the validation split.
	- Report validation accuracy and loss as indicators of model performance.

5. **Real-Time Gesture Recognition**
	- Initialize the webcam stream and MediaPipe Hands.
	- For each frame, detect hand landmarks and compute a bounding box around the hand.
	- Preprocess the crop to match training input dimensions (grayscale, resized, normalized).
	- Run the preprocessed image through the CNN to obtain class probabilities.
	- Select the letter with the highest probability as the predicted gesture.

6. **Text and Speech Output**
	- Display the text "Detected Gesture: <letter>" on the video frame.
	- Use pyttsx3 to vocalize the detected letter, with a cooldown and change-detection mechanism to prevent constant repetition.

## Applications

- **Assistive Communication**: Enables real-time communication support for people who use sign language when interacting with non-signers.
- **Education and Training**: Can be used as a learning aid for teaching ASL alphabet gestures to beginners.
- **Human–Computer Interaction**: Forms a basis for gesture-based interfaces and command systems.
- **Public Service Kiosks**: Can be integrated into information kiosks or service desks to support accessibility.

## Future Scope

- Extend recognition from static alphabet gestures to dynamic signs and full words or sentences using sequence models (e.g., LSTMs or transformers on keypoint sequences).
- Support multiple sign languages and regional variants by incorporating additional datasets.
- Improve robustness to variations in lighting, background, and camera angle using more advanced data augmentation and architectures.
- Deploy the system as a cross-platform desktop or mobile application.
- Integrate language modeling to form words and sentences from sequences of detected letters and gestures.
