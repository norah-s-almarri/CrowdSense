from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import datetime
import bcrypt
import random
from pydantic import BaseModel
import smtplib
from email.mime.text import MIMEText
from inference import run_model_on_video
import os
import shutil

SENDER_EMAIL = "Thunder.clloud606@gmail.com" 
APP_PASSWORD = "xrldsxvliljwyisa"

DATABASE_URL = "sqlite:///./crowd_sense.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_password_hash(password: str) -> str:
    salt = bcrypt.gensalt()
    hashed_bytes = bcrypt.hashpw(password.encode('utf-8'), salt)
    return hashed_bytes.decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

def send_otp_email(receiver_email: str, otp_code: str):
    try:
        msg = MIMEText(f"Welcome to Crowd Scene System!\n\nYour OTP code is: {otp_code}\n\nPlease use this code to proceed.")
        msg['Subject'] = "Your Authentication Code"
        msg['From'] = f"Crowd Scene System <{SENDER_EMAIL}>"
        msg['To'] = receiver_email

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"Email sent successfully to {receiver_email}")
    except Exception as e:
        print(f"Failed to send email: {e}")

class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, index=True)
    emotion = Column(String)
    confidence = Column(Float)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    email = Column(String, unique=True, index=True)
    password = Column(String)
    is_verified = Column(Boolean, default=False)
    otp = Column(String, nullable=True)

Base.metadata.create_all(bind=engine)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = r"C:\graduation_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class UserCreate(BaseModel):
    name: str
    email: str
    password: str

class VerifyRequest(BaseModel):
    email: str
    otp: str

class SignInRequest(BaseModel):
    email: str
    password: str

class ForgotPasswordRequest(BaseModel):
    email: str

class ResetPasswordRequest(BaseModel):
    email: str
    otp: str
    new_password: str

@app.post("/signup")
def create_user(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Email is already registered!")
    
    hashed_pw = get_password_hash(user.password)
    otp_code = str(random.randint(10000, 99999))
    
    new_user = User(name=user.name, email=user.email, password=hashed_pw, otp=otp_code)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    send_otp_email(user.email, otp_code)
    return {"message": "Account created successfully!"}

@app.post("/verify")
def verify_user(req: VerifyRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.otp != req.otp:
        raise HTTPException(status_code=400, detail="Invalid verification code")
    
    user.is_verified = True
    user.otp = None
    db.commit()
    return {"message": "Email verified successfully!"}

@app.post("/signin")
def signin_user(req: SignInRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=400, detail="Invalid email or password")
    
    if not verify_password(req.password, user.password):
        raise HTTPException(status_code=400, detail="Invalid email or password")
        
    if not user.is_verified:
        raise HTTPException(status_code=403, detail="Please verify your email first!")
        
    return {
        "message": "Signed in successfully!",
        "name": user.name,
        "email": user.email
    }

@app.post("/forgot-password")
def forgot_password(req: ForgotPasswordRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="Email not found")
    
    otp_code = str(random.randint(10000, 99999))
    user.otp = otp_code
    db.commit()
    
    send_otp_email(user.email, otp_code)
    return {"message": "OTP sent to your email!"}

@app.post("/reset-password")
def reset_password(req: ResetPasswordRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    if user.otp != req.otp:
        raise HTTPException(status_code=400, detail="Invalid OTP code")
        
    user.password = get_password_hash(req.new_password)
    user.otp = None 
    db.commit()
    return {"message": "Password reset successfully!"}

@app.get("/get-alerts/")
def get_alerts(db: Session = Depends(get_db)):
    return db.query(Alert).all()

@app.post("/api/analyze-video")
async def analyze_video(video: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, video.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        result = run_model_on_video(file_path)

        result["session_id"] = "REAL_001"
        result["saved_path"] = file_path

        return result

    except Exception as e:
        return {
            "status": "error",
            "session_id": "ERROR_001",
            "dominant_emotion": "-",
            "emotion_probabilities": {
                "Positive": "-",
                "Neutral": "-",
                "Negative": "-"
            },
            "message": str(e)
        }