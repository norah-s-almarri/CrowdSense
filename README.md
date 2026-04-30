# CrowdSense - Crowd Emotion Recognition System

This project is an AI-based system that analyzes crowd emotions from video using facial expressions and body posture.

## Features
- Face and body emotion analysis
- Real-time and recorded video analysis
- Interactive dashboard

## Technologies Used
- Python, PyTorch
- FastAPI
- HTML, CSS, JavaScript

## Setup Instructions
1. Install requirements:
   pip install -r requirements.txt

2. Download model from Google Drive

   The trained model is not included in GitHub due to file size limits.
   
   Download best_fusion.pt from Google Drive and place it in:
   
   backend/checkpoints_local/best_fusion.pt
   
   drive link: https://drive.google.com/drive/folders/1jLDz8PFlELdCb56rk3AZnBe0CLWzq8Ao?usp=sharing

4. Run backend:
   python main.py
