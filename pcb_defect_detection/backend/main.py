from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import sys
import shutil
import uuid
import json
from typing import List, Dict, Any

sys.path.append(str(Path(__file__).parent))

from inference.detector import detector
from reports.generate_report import (
    save_detection_history,
    get_detection_history,
    generate_comparison_report
)

backend_dir = Path(__file__).parent
project_root = backend_dir.parent
frontend_dir = project_root / "frontend"
data_dir = project_root / "data"
models_dir = data_dir / "models"
uploads_dir = data_dir / "uploaded"
history_file = data_dir / "detection_history.json"
results_dir = data_dir / "results"
reports_dir = data_dir / "reports"

uploads_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)
reports_dir.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Загрузка моделей...")
    
    yolov8_path = models_dir / "yolov8s"
    if yolov8_path.exists():
        detector.load_model("yolov8s", str(yolov8_path))
    
    yolov11_path = models_dir / "yolov11s"
    if yolov11_path.exists():
        detector.load_model("yolov11s", str(yolov11_path))
    
    print(f"Загружено моделей: {len(detector.get_loaded_models())}")
    print(f"Доступные модели: {detector.get_loaded_models()}")
    
    yield
    
    print("Завершение работы")

app = FastAPI(
    title="PCB Scan",
    description="Система сканирования печатных плат PCB",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
app.mount("/data", StaticFiles(directory=str(data_dir)), name="data")


@app.get("/")
async def root():
    return FileResponse(frontend_dir / "index.html")


@app.get("/check")
async def check_page():
    return FileResponse(frontend_dir / "check.html")


@app.get("/compare")
async def compare_page():
    return FileResponse(frontend_dir / "compare.html")


@app.get("/dataset")
async def dataset_page():
    return FileResponse(frontend_dir / "dataset.html")


@app.get("/history")
async def history_page():
    return FileResponse(frontend_dir / "history.html")


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "message": "PCB Scan API is running",
        "loaded_models": detector.get_loaded_models()
    }


@app.get("/api/models")
async def get_loaded_models() -> List[str]:
    return detector.get_loaded_models()


@app.post("/api/detect")
async def detect_defects(
    image_path: str,
    model_name: str = "yolov8s",
    confidence: float = 0.5
):
    image_path_obj = Path(image_path)
    if not image_path_obj.exists():
        raise HTTPException(status_code=404, detail="Изображение не найдено")
    
    if not image_path_obj.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
        raise HTTPException(status_code=400, detail="Файл должен быть изображением")
    
    result = detector.detect(str(image_path_obj), model_name, confidence)
    
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    
    save_detection_history(result, str(history_file))
    
    return result


@app.post("/api/detect/upload")
async def detect_defects_upload(
    file: UploadFile = File(...),
    model_name: str = "yolov8s",
    confidence: float = 0.5
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Файл должен быть изображением")
    
    file_extension = Path(file.filename).suffix if file.filename else ".jpg"
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = uploads_dir / unique_filename
    
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    result = detector.detect(str(file_path), model_name, confidence)
    
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    
    result_filename = f"{unique_filename}_result.jpg"
    output_path = results_dir / result_filename
    detector.visualize_detections(str(file_path), result, str(output_path))
    
    result["uploaded_filename"] = file.filename
    result["result_image_path"] = str(output_path)
    save_detection_history(result, str(history_file))
    
    return {
        "detection": result,
        "result_image_url": f"/data/results/{result_filename}"
    }


@app.post("/api/compare")
async def compare_models(
    image_path: str,
    confidence: float = 0.5
):
    image_path_obj = Path(image_path)
    if not image_path_obj.exists():
        raise HTTPException(status_code=404, detail="Изображение не найдено")
    
    if not image_path_obj.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
        raise HTTPException(status_code=400, detail="Файл должен быть изображением")
    
    result = detector.compare_models(str(image_path_obj), confidence)
    
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    
    return result


@app.post("/api/compare/upload")
async def compare_models_upload(
    file: UploadFile = File(...),
    confidence: float = 0.5
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Файл должен быть изображением")
    
    file_extension = Path(file.filename).suffix if file.filename else ".jpg"
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = uploads_dir / unique_filename
    
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    result = detector.compare_models(str(file_path), confidence)
    
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    
    result_urls: Dict[str, str] = {}
    for model_name, detection in result.get("results", {}).items():
        result_filename = f"{unique_filename}_{model_name}_result.jpg"
        output_path = results_dir / result_filename
        detector.visualize_detections(str(file_path), detection, str(output_path))
        result_urls[model_name] = f"/data/results/{result_filename}"
    
    return {
        "comparison": result,
        "result_image_urls": result_urls
    }


@app.get("/api/history")
async def get_history():
    history = get_detection_history(str(history_file))
    return history


@app.delete("/api/history")
async def clear_history():
    history_path = Path(history_file)
    if history_path.exists():
        history_path.unlink()
    return {"message": "История очищена"}


@app.get("/api/reports/comparison")
async def generate_comparison():
    models_data: List[Dict[str, Any]] = []
    
    for model_dir in models_dir.iterdir():
        if model_dir.is_dir():
            metrics_file = model_dir / "metrics.json"
            if metrics_file.exists():
                with open(metrics_file, 'r', encoding='utf-8') as f:
                    metrics = json.load(f)
                    models_data.append(metrics)
    
    if not models_data:
        raise HTTPException(status_code=404, detail="Метрики не найдены")
    
    report_path = reports_dir / f"comparison_{uuid.uuid4()}.json"
    generate_comparison_report(models_data, str(report_path))
    
    return FileResponse(
        str(report_path),
        media_type="application/json",
        filename=report_path.name
    )


@app.get("/api/dataset/info")
async def get_dataset_info():
    prepared_dir = data_dir / "deep_pcb" / "prepared"
    
    info: Dict[str, Any] = {
        "exists": prepared_dir.exists(),
        "train_count": 0,
        "val_count": 0,
        "test_count": 0,
        "classes": ["missing_component", "damaged_trace", "short_circuit"]
    }
    
    if prepared_dir.exists():
        for split in ["train", "val", "test"]:
            split_dir = prepared_dir / split / "images"
            if split_dir.exists():
                count = len(list(split_dir.glob("*.jpg"))) + len(list(split_dir.glob("*.png")))
                info[f"{split}_count"] = count
    
    return info


@app.get("/api/dataset/samples")
async def get_dataset_samples(split: str = "test", limit: int = 10):
    prepared_dir = data_dir / "deep_pcb" / "prepared"
    split_dir = prepared_dir / split / "images"
    
    if not split_dir.exists():
        raise HTTPException(status_code=404, detail=f"Папка {split} не найдена")
    
    images = list(split_dir.glob("*.jpg")) + list(split_dir.glob("*.png"))
    images = images[:limit]
    
    return {
        "split": split,
        "count": len(images),
        "images": [
            {
                "filename": img.name,
                "path": f"/data/deep_pcb/prepared/{split}/images/{img.name}"
            }
            for img in images
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)