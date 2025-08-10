from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import text
from db import SessionLocal, Base, engine
from models import User, Chatbot, ImageData
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

# Load env
load_dotenv()

# App and DB setup
app = FastAPI()
Base.metadata.create_all(bind=engine)

model = SentenceTransformer("all-MiniLM-L6-v2")
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class CreateUserRequest(BaseModel):
    email: str

class CreateChatbotRequest(BaseModel):
    user_id: str
    name: str

class UploadImageRequest(BaseModel):
    user_id: str
    chatbot_id: str
    image_url: str

class AskQuestionRequest(BaseModel):
    user_id: str
    chatbot_id: str
    question: str

# Generate description from Groq Vision
def get_image_description(image_url: str) -> str:
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a highly skilled vision-language expert. Analyze this image thoroughly and provide a rich, detailed description. "
                            "Include all visible elements: objects, people, animals, vehicles, brands, text, facial expressions, emotions, poses, colors, materials, "
                            "scene layout, environment, count of items, background context, time of day, weather, and any other observable details. "
                            "Write everything in a single paragraph."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url}
                    }
                ],
            }
        ],
        temperature=0.7,
        max_completion_tokens=512,
        top_p=1,
    )
    return response.choices[0].message.content.strip()

def get_embedding(text: str) -> list[float]:
    return model.encode(text).tolist()



@app.post("/create-user/")
def create_user(request: CreateUserRequest, db: Session = Depends(get_db)):
    user = User(email=request.email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"user_id": user.id, "email": user.email}

@app.post("/create-chatbot/")
def create_chatbot(request: CreateChatbotRequest, db: Session = Depends(get_db)):
    chatbot = Chatbot(user_id=request.user_id, name=request.name)
    db.add(chatbot)
    db.commit()
    db.refresh(chatbot)
    return {"chatbot_id": chatbot.id, "name": chatbot.name}

@app.post("/upload-image/")
def upload_image(request: UploadImageRequest, db: Session = Depends(get_db)):
    description = get_image_description(request.image_url)
    embedding = get_embedding(description)

    image_data = ImageData(
        user_id=request.user_id,
        chatbot_id=request.chatbot_id,
        image_url=request.image_url,
        description=description,
        embedding=embedding
    )
    db.add(image_data)
    db.commit()
    db.refresh(image_data)

    return {
        "message": "Image added successfully",
        "image_id": image_data.id,
        "description": description
    }

@app.post("/ask/")
def ask_question(request: AskQuestionRequest, db: Session = Depends(get_db)):
    embedding = get_embedding(request.question)

    results = db.execute(
        text("""
            SELECT id, image_url, description, embedding <#> (:embedding)::vector AS similarity
            FROM image_data
            WHERE user_id = :user_id AND chatbot_id = :chatbot_id
            ORDER BY embedding <#> (:embedding)::vector
            LIMIT 5
        """),
        {"embedding": embedding, "user_id": request.user_id, "chatbot_id": request.chatbot_id}
    ).mappings().all()

    filtered = [r for r in results if r["similarity"] <= 0.7]

    if not filtered:
        raise HTTPException(status_code=404, detail="No relevant image found.")

    prompt = [
        {
            "type": "text",
            "text": (
                "You are a helpful AI assistant. Use the image descriptions and image content below to answer the user's question. "
                "If the information is unclear or insufficient, respond with: 'Sorry, I don’t have enough information.'"
            )
        },
        {"type": "text", "text": f"Question: {request.question}"}
    ]

    for i, r in enumerate(filtered):
        prompt.append({"type": "text", "text": f"Image {i+1} Description: {r['description']}"} )
        prompt.append({"type": "image_url", "image_url": {"url": r["image_url"]}} )

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_completion_tokens=1024,
        top_p=1,
    )

    return {
        "question": request.question,

        "response": response.choices[0].message.content.strip()
    }