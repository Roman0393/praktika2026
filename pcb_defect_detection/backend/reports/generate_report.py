from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import json


def save_detection_history(detection_result: Dict[str, Any], 
                          history_file: str) -> None:
    history_path = Path(history_file)
    
    if history_path.exists():
        with open(history_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    else:
        history = []
    
    detection_result['timestamp'] = datetime.now().isoformat()
    history.append(detection_result)
    history = history[-100:]
    
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def get_detection_history(history_file: str) -> List[Dict[str, Any]]:
    history_path = Path(history_file)
    
    if not history_path.exists():
        return []
    
    with open(history_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def generate_comparison_report(models_data: List[Dict[str, Any]], 
                               output_path: str) -> str:
    report = {
        'title': 'Сравнение архитектур моделей',
        'generated_at': datetime.now().isoformat(),
        'models': models_data,
        'summary': {}
    }
    
    if models_data:
        best_accuracy = max(models_data, key=lambda x: x.get('test', {}).get('mAP50', 0))
        fastest = min(models_data, key=lambda x: x.get('avg_inference_ms', float('inf')))
        
        report['summary'] = {
            'best_accuracy': {
                'model': best_accuracy.get('model'),
                'mAP50': best_accuracy.get('test', {}).get('mAP50', 0)
            },
            'fastest': {
                'model': fastest.get('model'),
                'inference_ms': fastest.get('avg_inference_ms', 0)
            }
        }
    
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path_obj, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    return str(output_path_obj)


def generate_text_report(models_data: List[Dict[str, Any]], 
                        output_path: str) -> str:
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("ОТЧЁТ ПО СРАВНЕНИЮ АРХИТЕКТУР МОДЕЛЕЙ")
    report_lines.append("для обнаружения дефектов на печатных платах")
    report_lines.append("=" * 80)
    report_lines.append("")
    report_lines.append(f"Дата генерации: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
    report_lines.append("")
    
    report_lines.append("МОДЕЛИ:")
    report_lines.append("-" * 80)
    
    for model in models_data:
        report_lines.append(f"\nМодель: {model.get('model', 'Unknown')}")
        report_lines.append(f"  Время обучения: {model.get('training_time_minutes', 0):.2f} мин")
        report_lines.append(f"  Размер модели: {model.get('model_size_mb', 0):.2f} MB")
        report_lines.append(f"  Время инференса: {model.get('avg_inference_ms', 0):.2f} мс")
        
        val = model.get('validation', {})
        report_lines.append(f"  Validation mAP50: {val.get('mAP50', 0):.4f}")
        report_lines.append(f"  Validation mAP50-95: {val.get('mAP50_95', 0):.4f}")
        
        test = model.get('test', {})
        report_lines.append(f"  Test mAP50: {test.get('mAP50', 0):.4f}")
        report_lines.append(f"  Test mAP50-95: {test.get('mAP50_95', 0):.4f}")
    
    report_lines.append("\n" + "=" * 80)
    report_lines.append("ВЫВОДЫ:")
    report_lines.append("-" * 80)
    
    if models_data:
        best = max(models_data, key=lambda x: x.get('test', {}).get('mAP50', 0))
        fastest = min(models_data, key=lambda x: x.get('avg_inference_ms', float('inf')))
        
        report_lines.append(f"Лучшая точность (mAP50): {best.get('model')} - {best.get('test', {}).get('mAP50', 0):.4f}")
        report_lines.append(f"Наибольшая скорость: {fastest.get('model')} - {fastest.get('avg_inference_ms', 0):.2f} мс")
    
    report_lines.append("=" * 80)
    
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path_obj, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    return str(output_path_obj)