from sqlalchemy import Column, Integer, String, Float, DateTime, Text, ForeignKey, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base

class PCBModel(Base):
    __tablename__ = "pcb_models"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    images = relationship("PCBImage", back_populates="pcb_model")

class PCBImage(Base):
    __tablename__ = "pcb_images"
    
    id = Column(Integer, primary_key=True, index=True)
    pcb_model_id = Column(Integer, ForeignKey("pcb_models.id"))
    filename = Column(String)
    filepath = Column(String)
    image_type = Column(String)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    
    pcb_model = relationship("PCBModel", back_populates="images")
    annotations = relationship("Annotation", back_populates="image")
    inferences = relationship("InferenceResult", back_populates="image")

class Annotation(Base):
    __tablename__ = "annotations"
    
    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("pcb_images.id"))
    annotation_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    image = relationship("PCBImage", back_populates="annotations")

class InferenceResult(Base):
    __tablename__ = "inference_results"
    
    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("pcb_images.id"))
    model_name = Column(String)
    model_path = Column(String)
    detections = Column(JSON)
    inference_time = Column(Float)
    result_image_path = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    image = relationship("PCBImage", back_populates="inferences")

class ModelComparison(Base):
    __tablename__ = "model_comparisons"
    
    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String)
    architecture = Column(String)
    mAP50 = Column(Float)
    mAP50_95 = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    inference_time = Column(Float)
    model_size_mb = Column(Float)
    params_count = Column(Integer)
    training_epochs = Column(Integer)
    input_size = Column(String)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)