from django.contrib import admin
from .models import ClimateData, TrainedModel, Prediction


@admin.register(ClimateData)
class ClimateDataAdmin(admin.ModelAdmin):
    list_display  = ('entity_1', 'relation', 'entity_2', 'location', 'risk', 'sdg_goal', 'climate_score')
    list_filter   = ('relation', 'risk', 'location', 'sdg_goal')
    search_fields = ('text', 'entity_1', 'entity_2', 'location')


@admin.register(TrainedModel)
class TrainedModelAdmin(admin.ModelAdmin):
    list_display  = ('name', 'model_type', 'target_field', 'accuracy', 'precision', 'recall', 'f1_score', 'trained_at')
    list_filter   = ('model_type', 'target_field', 'is_active')
    readonly_fields = ('trained_at',)


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('input_text', 'predicted_label', 'confidence', 'model', 'created_at')
    readonly_fields = ('created_at',)
