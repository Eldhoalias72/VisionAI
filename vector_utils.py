from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from models import ImageData

model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text: str) -> list[float]:
    return model.encode(text).tolist()

def add_image_data(db: Session, user_id: str, chatbot_id: str, image_url: str, description: str):
    embedding = get_embedding(description)

    image_data = ImageData(
        user_id=user_id,
        chatbot_id=chatbot_id,
        image_url=image_url,
        description=description,
        embedding=embedding
    )

    db.add(image_data)
    db.commit()
    db.refresh(image_data)

    return {
        "id": image_data.id,
        "image_url": image_data.image_url,
        "description": image_data.description,
        "embedding_dimension": len(image_data.embedding)
    }