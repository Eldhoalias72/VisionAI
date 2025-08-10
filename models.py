from sqlalchemy import Column, Integer, String, Text, Float, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB, ARRAY
from sqlalchemy.ext.mutable import MutableList
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

from db import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False)

    chatbots = relationship("Chatbot", back_populates="user")
    images = relationship("ImageData", back_populates="user")


class Chatbot(Base):
    __tablename__ = "chatbots"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    name = Column(String(255), nullable=False)

    user = relationship("User", back_populates="chatbots")
    images = relationship("ImageData", back_populates="chatbot")


class ImageData(Base):
    __tablename__ = "image_data"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    chatbot_id = Column(Integer, ForeignKey("chatbots.id", ondelete="SET NULL"), nullable=True)
    image_url = Column(Text, nullable=False)
    description = Column(Text, nullable=False)
    embedding = Column(Vector(384), nullable=False)

    user = relationship("User", back_populates="images")
    chatbot = relationship("Chatbot", back_populates="images")
