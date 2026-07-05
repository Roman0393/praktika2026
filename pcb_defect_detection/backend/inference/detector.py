from ultralytics import YOLO
from pathlib import Path
import torch
import cv2
import base64
import numpy as np
from typing import List, Dict, Any, Optional
import time


class PCBDefectDetector:
    
    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.class_names: Dict[int, str] = {
            0: 'missing_component',
            1: 'damaged_trace',
            2: 'short_circuit'
        }
        self.class_colors: Dict[str, tuple] = {
            'missing_component': (255, 0, 0),
            'damaged_trace': (0, 255, 0),
            'short_circuit': (0, 0, 255)
        }
    
    def load_model(self, model_name: str, model_path: str) -> bool:
        try:
            model_file = Path(model_path) / f"{model_name}_pcb" / "weights" / "best.pt"
            if not model_file.exists():
                print(f"Модель не найдена: {model_file}")
                return False
            
            self.models[model_name] = YOLO(str(model_file))
            self.models[model_name].to(self.device)
            print(f"Модель {model_name} загружена на {self.device}")
            return True
        except Exception as e:
            print(f"Ошибка загрузки модели {model_name}: {e}")
            return False
    
    def detect(self, image_path: str, model_name: str = "yolov8s", 
               confidence_threshold: float = 0.5) -> Dict[str, Any]:
        if model_name not in self.models:
            return {"error": f"Модель {model_name} не загружена"}
        
        start_time = time.time()
        
        results = self.models[model_name](
            image_path, 
            conf=confidence_threshold,
            verbose=False
        )
        
        inference_time = time.time() - start_time
        
        detections: List[Dict[str, Any]] = []
        result = results[0]
        
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            class_name = self.class_names.get(class_id, f"class_{class_id}")
            
            detections.append({
                "bbox": {
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                    "width": float(x2 - x1),
                    "height": float(y2 - y1)
                },
                "confidence": confidence,
                "class": class_name,
                "class_id": class_id
            })
        
        return {
            "image_path": str(image_path),
            "model_used": model_name,
            "inference_time_ms": round(inference_time * 1000, 2),
            "num_detections": len(detections),
            "detections": detections,
            "image_width": int(result.orig_shape[1]),
            "image_height": int(result.orig_shape[0])
        }
    
    def visualize_detections(self, image_path: str, detections: Dict[str, Any], 
                            output_path: Optional[str] = None) -> str:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Не удалось открыть изображение: {image_path}")
        
        img_height, img_width = img.shape[:2]
        
        line_thickness = max(4, min(img_width, img_height) // 180)
        font_scale = max(0.9, min(img_width, img_height) / 900)
        
        for det in detections.get("detections", []):
            bbox = det["bbox"]
            x1, y1 = int(bbox["x1"]), int(bbox["y1"])
            x2, y2 = int(bbox["x2"]), int(bbox["y2"])
            
            class_name = det["class"]
            confidence = det["confidence"]
            base_color = self.class_colors.get(class_name, (255, 255, 255))
            
            cv2.rectangle(img, (x1, y1), (x2, y2), base_color, line_thickness)
            
            label = f"{class_name}: {confidence:.2f}"
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness
            )
            
            padding = 6
            cv2.rectangle(
                img, 
                (x1 - padding, y1 - label_height - padding - 4), 
                (x1 + label_width + padding, y1), 
                base_color, 
                -1
            )
            
            cv2.putText(
                img, label, (x1, y1 - padding - 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 
                line_thickness, cv2.LINE_AA
            )
        
        if output_path:
            output_path_obj = Path(output_path)
            output_path_obj.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path_obj), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return str(output_path_obj)
        else:
            _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return base64.b64encode(buffer.tobytes()).decode('utf-8')  # type: ignore
    
    def compare_models(self, image_path: str, confidence_threshold: float = 0.5) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        
        for model_name in self.models.keys():
            results[model_name] = self.detect(
                str(image_path), 
                model_name, 
                confidence_threshold
            )
        
        return {
            "image_path": str(image_path),
            "models_compared": list(self.models.keys()),
            "results": results
        }
    
    def get_loaded_models(self) -> List[str]:
        return list(self.models.keys())
    
    def unload_model(self, model_name: str) -> bool:
        if model_name in self.models:
            del self.models[model_name]
            print(f"Модель {model_name} выгружена")
            return True
        return False


detector: PCBDefectDetector = PCBDefectDetector()