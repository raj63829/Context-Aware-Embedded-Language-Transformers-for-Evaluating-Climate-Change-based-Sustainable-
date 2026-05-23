import os
import django

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'climate_sdg_project.settings')
django.setup()

from climate_app.models import TrainedModel
from climate_app.ml_models.ml_engine import train_model
from django.conf import settings

DATASET_PATH      = str(settings.DATASET_PATH)
TRAINED_MODELS_DIR = str(settings.TRAINED_MODELS_DIR)
MEDIA_DIR         = str(settings.MEDIA_ROOT)

def main():
    models = TrainedModel.objects.filter(is_active=True)
    total = len(models)
    print(f"Found {total} active models to retrain.")
    
    for idx, tm in enumerate(models, 1):
        print(f"[{idx}/{total}] Retraining '{tm.name}' ({tm.model_type} for target '{tm.target_field}')...")
        try:
            result = train_model(
                dataset_path=DATASET_PATH,
                model_type=tm.model_type,
                target_field=tm.target_field,
                trained_models_dir=TRAINED_MODELS_DIR,
                media_dir=MEDIA_DIR,
            )
            tm.accuracy = result['accuracy']
            tm.precision = result['precision']
            tm.recall = result['recall']
            tm.f1_score = result['f1_score']
            tm.model_file = result['model_file']
            tm.vectorizer_file = result['vectorizer_file']
            tm.label_encoder_file = result['label_encoder_file']
            tm.confusion_matrix_img = result['confusion_matrix_img']
            tm.training_samples = result['training_samples']
            tm.test_samples = result['test_samples']
            tm.num_classes = result['num_classes']
            tm.class_labels = result['class_labels']
            tm.save()
            print(f"   Success! Accuracy updated to: {tm.accuracy:.2%}")
        except Exception as e:
            print(f"   Error retraining '{tm.name}': {e}")

    # Check if we have at least one 'risk' model. If not, create a default one so the dashboard card isn't empty!
    risk_models = TrainedModel.objects.filter(target_field='risk', is_active=True)
    if not risk_models.exists():
        print("\nNo 'risk' target model found! Creating a default one so the dashboard is fully populated...")
        try:
            result = train_model(
                dataset_path=DATASET_PATH,
                model_type='logistic_regression',
                target_field='risk',
                trained_models_dir=TRAINED_MODELS_DIR,
                media_dir=MEDIA_DIR,
            )
            TrainedModel.objects.create(
                name="Default Risk Model",
                model_type="logistic_regression",
                target_field="risk",
                accuracy=result['accuracy'],
                precision=result['precision'],
                recall=result['recall'],
                f1_score=result['f1_score'],
                model_file=result['model_file'],
                vectorizer_file=result['vectorizer_file'],
                label_encoder_file=result['label_encoder_file'],
                confusion_matrix_img=result['confusion_matrix_img'],
                training_samples=result['training_samples'],
                test_samples=result['test_samples'],
                num_classes=result['num_classes'],
                class_labels=result['class_labels'],
            )
            print("   Success! Default Risk Model trained and added to database.")
        except Exception as e:
            print(f"   Error training Default Risk Model: {e}")

if __name__ == "__main__":
    main()
