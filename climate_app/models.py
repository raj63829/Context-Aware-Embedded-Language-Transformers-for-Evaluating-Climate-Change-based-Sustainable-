from django.db import models
from django.contrib.auth.models import User


class ClimateData(models.Model):
    """Stores parsed climate/SDG records from the CSV dataset."""
    text = models.TextField()
    entity_1 = models.CharField(max_length=200)
    entity_1_type = models.CharField(max_length=100)
    relation = models.CharField(max_length=100)
    entity_2 = models.CharField(max_length=200)
    entity_2_type = models.CharField(max_length=100)
    location = models.CharField(max_length=100)
    risk = models.CharField(max_length=100)
    solution = models.CharField(max_length=200)
    climate_score = models.FloatField()
    sdg_goal = models.CharField(max_length=50)
    created_date = models.DateField(null=True, blank=True)

    class Meta:
        verbose_name = 'Climate Data Record'
        verbose_name_plural = 'Climate Data Records'

    def __str__(self):
        return f"{self.entity_1} → {self.relation} → {self.entity_2} [{self.location}]"


class TrainedModel(models.Model):
    """Metadata for each trained ML model."""
    MODEL_CHOICES = [
        ('logistic_regression', 'Logistic Regression'),
        ('random_forest', 'Random Forest'),
        ('svm', 'Support Vector Machine'),
        ('naive_bayes', 'Naive Bayes'),
        ('gradient_boosting', 'Gradient Boosting'),
    ]
    TARGET_CHOICES = [
        ('relation', 'Relation Type'),
        ('risk', 'Risk Category'),
    ]

    name = models.CharField(max_length=100)
    model_type = models.CharField(max_length=50, choices=MODEL_CHOICES)
    target_field = models.CharField(max_length=50, choices=TARGET_CHOICES, default='relation')
    accuracy = models.FloatField(default=0.0)
    precision = models.FloatField(default=0.0)
    recall = models.FloatField(default=0.0)
    f1_score = models.FloatField(default=0.0)
    model_file = models.CharField(max_length=255, blank=True)
    vectorizer_file = models.CharField(max_length=255, blank=True)
    label_encoder_file = models.CharField(max_length=255, blank=True)
    confusion_matrix_img = models.CharField(max_length=255, blank=True)
    trained_at = models.DateTimeField(auto_now_add=True)
    training_samples = models.IntegerField(default=0)
    test_samples = models.IntegerField(default=0)
    num_classes = models.IntegerField(default=0)
    class_labels = models.TextField(blank=True)  # JSON list
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ['-trained_at']

    def __str__(self):
        return f"{self.name} (Acc: {self.accuracy:.2%})"


class Prediction(models.Model):
    """Log of every prediction made via the prediction interface."""
    model = models.ForeignKey(TrainedModel, on_delete=models.CASCADE, related_name='predictions')
    input_text = models.TextField()
    predicted_label = models.CharField(max_length=100)
    confidence = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"'{self.input_text[:40]}' → {self.predicted_label}"
