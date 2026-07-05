from ultralytics import YOLO
from pathlib import Path
import yaml
import torch
import json

def train_yolov11():
    """Обучение YOLOv11s на датасете PCB"""
    
    # Пути
    script_dir = Path(__file__).parent.parent
    project_root = script_dir.parent
    data_dir = project_root / "data" / "deep_pcb" / "prepared"
    
    # YAML файл (тот же что и для YOLOv8)
    yaml_file = data_dir / "pcb_dataset.yaml"
    
    print(f"📄 Используем YAML: {yaml_file}")
    
    # Создаём директорию для моделей
    models_dir = project_root / "data" / "models" / "yolov11s"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Загружаем предобученную модель YOLOv11s
    print("\n📥 Загрузка предобученной модели YOLOv11s...")
    model = YOLO('yolo11s.pt')
    
    # Проверяем CUDA
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Используемое устройство: {device}")
    
    # Параметры обучения
    print("\n🚀 Начало обучения YOLOv11s...")
    results = model.train(
        data=str(yaml_file),
        epochs=50,
        imgsz=640,
        batch=8,
        device=device,
        name='yolov11s_pcb',
        patience=10,
        save=True,
        save_period=5,
        plots=True,
        project=str(models_dir),
        exist_ok=True,
        workers=2,
        verbose=True
    )
    
    print(f"\n🎉 Обучение завершено!")
    print(f"📁 Результаты: {models_dir}")
    
    # Валидация
    print("\n📊 Валидация...")
    metrics = model.val()
    
    print(f"\n📈 Validation метрики:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    # Тестирование
    print("\n🧪 Тестирование...")
    test_metrics = model.val(split='test')
    print(f"\n📈 Test метрики:")
    print(f"  mAP50: {test_metrics.box.map50:.4f}")
    print(f"  mAP50-95: {test_metrics.box.map:.4f}")
    
    # Сохраняем метрики
    metrics_dict = {
        'model': 'YOLOv11s',
        'validation': {
            'mAP50': float(metrics.box.map50),
            'mAP50_95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr)
        },
        'test': {
            'mAP50': float(test_metrics.box.map50),
            'mAP50_95': float(test_metrics.box.map),
            'precision': float(test_metrics.box.mp),
            'recall': float(test_metrics.box.mr)
        }
    }
    
    metrics_file = models_dir / 'metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Метрики сохранены: {metrics_file}")
    
    return results

if __name__ == "__main__":
    train_yolov11()