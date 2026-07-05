from ultralytics import YOLO
from pathlib import Path
import yaml
import torch
import os

def train_yolov8():
    """Обучение YOLOv8s на датасете PCB"""
    
    # Пути
    script_dir = Path(__file__).parent.parent
    project_root = script_dir.parent
    data_dir = project_root / "data" / "deep_pcb" / "prepared"
    
    # Создаём YAML файл для YOLO
    yaml_content = {
        'path': str(data_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': 3,  # number of classes
        'names': [
            'missing_component',
            'damaged_trace',
            'short_circuit'
        ]
    }
    
    yaml_file = data_dir / "pcb_dataset.yaml"
    with open(yaml_file, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)
    
    print(f"✅ YAML файл создан: {yaml_file}")
    
    # Создаём директорию для моделей
    models_dir = project_root / "data" / "models" / "yolov8s"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Загружаем предобученную модель YOLOv8s
    # Используем автоматическую загрузку весов
    print("\n📥 Загрузка предобученной модели YOLOv8s...")
    model = YOLO('yolov8s.pt')
    
    # Проверяем доступность CUDA
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f" Используемое устройство: {device}")
    
    # Параметры обучения
    print("\n🚀 Начало обучения...")
    results = model.train(
        data=str(yaml_file),
        epochs=50,
        imgsz=640,
        batch=8,
        device=device,
        name='yolov8s_pcb',
        patience=10,
        save=True,
        save_period=5,
        plots=True,
        project=str(models_dir),
        exist_ok=True,
        workers=2,
        optimizer='SGD',
        lr0=0.01,
        lrf=0.1,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        pose=12.0,
        kobj=1.0,
        label_smoothing=0.0,
        nbs=64,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        cfg=None,
        tracker=None,
        verbose=True
    )
    
    print(f"\n🎉 Обучение завершено!")
    print(f"📁 Результаты сохранены в: {models_dir}")
    
    # Валидация модели
    print("\n📊 Валидация модели...")
    metrics = model.val()
    
    print(f"\n📈 Метрики на validation set:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    # Тестирование на test set
    print("\n🧪 Тестирование на test set...")
    test_metrics = model.val(split='test')
    print(f"\n📈 Метрики на test set:")
    print(f"  mAP50: {test_metrics.box.map50:.4f}")
    print(f"  mAP50-95: {test_metrics.box.map:.4f}")
    
    # Сохраняем метрики в JSON
    metrics_dict = {
        'model': 'YOLOv8s',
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
    
    import json
    metrics_file = models_dir / 'metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Метрики сохранены в: {metrics_file}")
    
    return results

if __name__ == "__main__":
    train_yolov8()