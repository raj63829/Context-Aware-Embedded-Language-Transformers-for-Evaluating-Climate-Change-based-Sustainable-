from django import forms
from .models import TrainedModel


class TrainModelForm(forms.Form):
    MODEL_CHOICES = [
        ('logistic_regression', 'Logistic Regression'),
        ('random_forest',       'Random Forest'),
        ('svm',                 'Support Vector Machine (Linear)'),
        ('naive_bayes',         'Naive Bayes'),
        ('gradient_boosting',   'Gradient Boosting'),
    ]
    TARGET_CHOICES = [
        ('relation', 'Relation Type  (causes / triggers / affects …)'),
        ('risk',     'Risk Category  (Crop Failure / Health Emergency …)'),
    ]

    model_type   = forms.ChoiceField(choices=MODEL_CHOICES,  label='Algorithm')
    target_field = forms.ChoiceField(choices=TARGET_CHOICES, label='Prediction Target')
    model_name   = forms.CharField(
        max_length=100,
        label='Model Name',
        widget=forms.TextInput(attrs={'placeholder': 'e.g. RF Relation Classifier v1'}),
    )


class PredictionForm(forms.Form):
    model_id   = forms.ChoiceField(label='Select Model')
    input_text = forms.CharField(
        label='Input Text',
        widget=forms.Textarea(attrs={
            'rows': 4,
            'placeholder': (
                'Enter climate-related text, e.g.\n'
                '"CO2 Emissions in India contribute to increasing sea levels '
                'causing coastal flooding and triggering migration."'
            ),
        }),
    )

    def __init__(self, *args, **kwargs):
        models = kwargs.pop('models', [])
        super().__init__(*args, **kwargs)
        self.fields['model_id'].choices = [
            (m.id, f"{m.name}  [{m.get_target_field_display()}]  — Acc {m.accuracy:.2%}")
            for m in models
        ]
