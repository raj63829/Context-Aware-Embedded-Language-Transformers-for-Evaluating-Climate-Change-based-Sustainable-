"""
views.py — Climate SDG ML Django Application
=============================================
Provides:
  /                    → Landing page
  /dashboard/          → Dataset overview + charts
  /train/              → Train a new ML model
  /models/             → List / compare all trained models
  /models/<id>/        → Detailed metrics for one model
  /predict/            → Make predictions with a trained model
  /login/ /logout/     → Auth
"""

import json
import logging
import os
import csv
from datetime import datetime

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.http import JsonResponse, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .forms import PredictionForm, TrainModelForm
from .ml_models.ml_engine import (
    get_dataset_stats, predict, train_model,
    generate_knowledge_graph, map_sdg, extract_entities
)
from .models import ClimateData, Prediction, TrainedModel

logger = logging.getLogger(__name__)

DATASET_PATH      = str(settings.DATASET_PATH)
TRAINED_MODELS_DIR = str(settings.TRAINED_MODELS_DIR)
MEDIA_DIR         = str(settings.MEDIA_ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# Auth
# ─────────────────────────────────────────────────────────────────────────────

def landing(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    return render(request, 'climate_app/landing.html')


def register_view(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, f'Account created! Welcome, {user.username}.')
            return redirect('dashboard')
    else:
        form = UserCreationForm()
    return render(request, 'climate_app/register.html', {'form': form})


def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect(request.GET.get('next', 'dashboard'))
        messages.error(request, 'Invalid username or password.')
    else:
        form = AuthenticationForm()
    return render(request, 'climate_app/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('landing')


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def dashboard(request):
    stats = get_dataset_stats(DATASET_PATH)
    trained = TrainedModel.objects.filter(is_active=True)

    # Best model per target
    best_relation = (
        TrainedModel.objects
        .filter(target_field='relation', is_active=True)
        .order_by('-accuracy').first()
    )
    best_risk = (
        TrainedModel.objects
        .filter(target_field='risk', is_active=True)
        .order_by('-accuracy').first()
    )

    context = {
        'stats':         stats,
        'trained_count': trained.count(),
        'best_relation': best_relation,
        'best_risk':     best_risk,
        # JSON for Chart.js
        'relations_json':  json.dumps(stats['relations']),
        'risks_json':      json.dumps(stats['risks']),
        'locations_json':  json.dumps(stats['locations']),
        'score_hist_json': json.dumps(stats['score_hist']),
    }
    return render(request, 'climate_app/dashboard.html', context)


# ─────────────────────────────────────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def train_view(request):
    form = TrainModelForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        model_type   = form.cleaned_data['model_type']
        target_field = form.cleaned_data['target_field']
        model_name   = form.cleaned_data['model_name']

        try:
            result = train_model(
                dataset_path=DATASET_PATH,
                model_type=model_type,
                target_field=target_field,
                trained_models_dir=TRAINED_MODELS_DIR,
                media_dir=MEDIA_DIR,
            )
            tm = TrainedModel.objects.create(
                name=model_name,
                model_type=model_type,
                target_field=target_field,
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
            messages.success(
                request,
                f'✅ "{model_name}" trained successfully! '
                f'Accuracy: {result["accuracy"]:.2%}'
            )
            return redirect('model_detail', pk=tm.pk)
        except Exception as exc:
            logger.exception('Training failed')
            messages.error(request, f'Training failed: {exc}')

    return render(request, 'climate_app/train.html', {'form': form})


# ─────────────────────────────────────────────────────────────────────────────
# Model List & Comparison
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def model_list(request):
    models = TrainedModel.objects.filter(is_active=True)

    # Build comparison chart data
    relation_models = models.filter(target_field='relation').order_by('trained_at')
    risk_models     = models.filter(target_field='risk').order_by('trained_at')

    def _chart_data(qs):
        return {
            'labels':    [m.name for m in qs],
            'accuracy':  [round(m.accuracy  * 100, 2) for m in qs],
            'precision': [round(m.precision * 100, 2) for m in qs],
            'recall':    [round(m.recall    * 100, 2) for m in qs],
            'f1':        [round(m.f1_score  * 100, 2) for m in qs],
        }

    context = {
        'models':              models,
        'relation_chart_json': json.dumps(_chart_data(relation_models)),
        'risk_chart_json':     json.dumps(_chart_data(risk_models)),
    }
    return render(request, 'climate_app/model_list.html', context)


@login_required
def model_detail(request, pk):
    tm = get_object_or_404(TrainedModel, pk=pk)
    class_labels = json.loads(tm.class_labels) if tm.class_labels else []

    # Confusion matrix image URL
    cm_url = None
    if tm.confusion_matrix_img:
        cm_url = settings.MEDIA_URL + tm.confusion_matrix_img

    recent_preds = tm.predictions.order_by('-created_at')[:10]

    context = {
        'tm':           tm,
        'class_labels': class_labels,
        'cm_url':       cm_url,
        'recent_preds': recent_preds,
    }
    return render(request, 'climate_app/model_detail.html', context)


@login_required
def delete_model(request, pk):
    tm = get_object_or_404(TrainedModel, pk=pk)
    tm.is_active = False
    tm.save()
    messages.success(request, f'Model "{tm.name}" has been removed.')
    return redirect('model_list')


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def predict_view(request):
    active_models = TrainedModel.objects.filter(is_active=True)
    form = PredictionForm(models=active_models)
    result = None

    if request.method == 'POST':
        form = PredictionForm(request.POST, models=active_models)
        if form.is_valid():
            model_id   = form.cleaned_data['model_id']
            input_text = form.cleaned_data['input_text']

            tm = get_object_or_404(TrainedModel, pk=model_id)
            try:
                pred = predict(input_text, tm, TRAINED_MODELS_DIR)
                # Log prediction
                Prediction.objects.create(
                    model=tm,
                    input_text=input_text,
                    predicted_label=pred['predicted_label'],
                    confidence=pred['confidence'],
                )
                result = {
                    'label':      pred['predicted_label'],
                    'confidence': pred['confidence'],
                    'model_name': tm.name,
                    'target':     tm.get_target_field_display(),
                    'entity_1':   pred['entity_1'],
                    'entity_2':   pred['entity_2'],
                    'location':   pred['location'],
                    'sdg_goal':   pred['sdg_goal'],
                    'input_text': input_text,
                }
            except Exception as exc:
                messages.error(request, f'Prediction failed: {exc}')

    context = {
        'form':          form,
        'result':        result,
        'recent_preds':  Prediction.objects.order_by('-created_at')[:8],
    }
    return render(request, 'climate_app/predict.html', context)


# ─────────────────────────────────────────────────────────────────────────────
# API endpoint for live chart refresh
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def api_model_metrics(request, pk):
    tm = get_object_or_404(TrainedModel, pk=pk)
    return JsonResponse({
        'name':      tm.name,
        'accuracy':  tm.accuracy,
        'precision': tm.precision,
        'recall':    tm.recall,
        'f1_score':  tm.f1_score,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Upload & Sync
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def upload_dataset(request):
    active_dataset = request.session.get('active_dataset', DATASET_PATH)
    active_dataset_name = os.path.basename(active_dataset)
    
    if request.method == 'POST' and request.FILES.get('csv_file'):
        csv_file = request.FILES['csv_file']
        if not csv_file.name.endswith('.csv'):
            messages.error(request, 'Please upload a valid CSV file.')
            return redirect('upload_dataset')
            
        try:
            # Save uploaded file
            save_dir = os.path.join(settings.BASE_DIR, 'dataset')
            os.makedirs(save_dir, exist_ok=True)
            custom_path = os.path.join(save_dir, f"uploaded_{csv_file.name}")
            
            with open(custom_path, 'wb+') as destination:
                for chunk in csv_file.chunks():
                    destination.write(chunk)
                    
            # Set active dataset in session
            request.session['active_dataset'] = custom_path
            
            # Sync to ClimateData table
            with open(custom_path, 'r', encoding='utf-8', errors='ignore') as f:
                reader = csv.DictReader(f)
                new_records = []
                
                # Delete existing records for clean sync
                ClimateData.objects.all().delete()
                
                for row in reader:
                    try:
                        score = float(row.get('climate_score', 0.5))
                    except (ValueError, TypeError):
                        score = 0.5
                        
                    created_date = None
                    date_str = row.get('created_date')
                    if date_str:
                        for fmt in ('%Y-%m-%d', '%d-%m-%Y', '%m/%d/%Y'):
                            try:
                                created_date = datetime.strptime(date_str, fmt).date()
                                break
                            except ValueError:
                                continue
                                
                    new_records.append(
                        ClimateData(
                            text=row.get('text', ''),
                            entity_1=row.get('entity_1', 'Metric'),
                            entity_1_type=row.get('entity_1_type', 'METRIC'),
                            relation=row.get('relation', 'affects'),
                            entity_2=row.get('entity_2', 'Event'),
                            entity_2_type=row.get('entity_2_type', 'EVENT'),
                            location=row.get('location', 'Global'),
                            risk=row.get('risk', 'Climate Risk'),
                            solution=row.get('solution', 'Conservation'),
                            climate_score=score,
                            sdg_goal=row.get('sdg_goal', 'SDG-13'),
                            created_date=created_date
                        )
                    )
                
                if new_records:
                    ClimateData.objects.bulk_create(new_records)
                    messages.success(request, f"Successfully uploaded '{csv_file.name}' and synced {len(new_records)} records to database!")
                else:
                    messages.warning(request, "Uploaded CSV file was empty or missing columns.")
                    
            return redirect('upload_dataset')
            
        except Exception as e:
            logger.exception("CSV upload failed")
            messages.error(request, f"Failed to parse and sync dataset: {e}")
            return redirect('upload_dataset')
            
    # Sample CSV download
    if request.GET.get('download_sample'):
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="sample_climate_dataset.csv"'
        writer = csv.writer(response)
        writer.writerow(['text', 'entity_1', 'entity_1_type', 'relation', 'entity_2', 'entity_2_type', 'location', 'risk', 'solution', 'climate_score', 'sdg_goal', 'created_date'])
        writer.writerow([
            'Reforestation in India improves water retention and mitigates drought risks significantly.',
            'Reforestation', 'SOLUTION', 'improves', 'water retention', 'METRIC', 'India', 'Water Shortage', 'Afforestation and planting trees', '0.85', 'SDG-6', '2026-05-23'
        ])
        writer.writerow([
            'Rising ocean temperatures trigger coral bleaching events and severe biodiversity loss near Australia.',
            'Rising ocean temperatures', 'METRIC', 'triggers', 'coral bleaching', 'EVENT', 'Australia', 'Biodiversity Loss', 'Coral reef restoration', '0.34', 'SDG-15', '2026-05-22'
        ])
        writer.writerow([
            'Installing solar grids in Kenya resolves energy shortages and prevents economic damages.',
            'Solar grids', 'SOLUTION', 'resolves', 'energy shortages', 'EVENT', 'Kenya', 'Energy Crisis', 'Decentralized mini-grids', '0.92', 'SDG-7', '2026-05-21'
        ])
        return response

    sample_records = ClimateData.objects.all()[:15]
    total_records = ClimateData.objects.count()
    
    context = {
        'active_dataset_name': active_dataset_name,
        'sample_records': sample_records,
        'total_records': total_records,
    }
    return render(request, 'climate_app/upload_dataset.html', context)


# ─────────────────────────────────────────────────────────────────────────────
# Semantic Knowledge Graph
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def knowledge_graph(request):
    active_dataset = request.session.get('active_dataset', DATASET_PATH)
    
    try:
        graph_data = generate_knowledge_graph(active_dataset, MEDIA_DIR)
        graph_image_url = settings.MEDIA_URL + graph_data['image_name']
        
        search_query = request.GET.get('q', '').strip().lower()
        node_type = request.GET.get('type', '')
        
        edges = graph_data['edges']
        nodes = graph_data['nodes']
        
        if search_query:
            edges = [e for e in edges if search_query in e['source'].lower() or search_query in e['target'].lower() or search_query in e['relation'].lower()]
            nodes = [n for n in nodes if search_query in n['name'].lower() or search_query in n['type'].lower()]
            
        if node_type:
            nodes = [n for n in nodes if n['type'] == node_type]
            
        context = {
            'graph_image_url': graph_image_url,
            'nodes': nodes,
            'edges': edges,
            'total_nodes': graph_data['total_nodes'],
            'total_edges': graph_data['total_edges'],
            'search_query': search_query,
            'node_type': node_type,
        }
    except Exception as e:
        logger.exception("Graph generation failed")
        messages.error(request, f"Failed to generate knowledge graph: {e}")
        context = {
            'graph_image_url': None,
            'nodes': [],
            'edges': [],
            'total_nodes': 0,
            'total_edges': 0,
        }
        
    return render(request, 'climate_app/knowledge_graph.html', context)


# ─────────────────────────────────────────────────────────────────────────────
# Climate Report Upload & NLP Analysis
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def analyze_report(request):
    report_analysis = None
    
    if request.method == 'POST' and request.FILES.get('report_file'):
        report_file = request.FILES['report_file']
        
        try:
            content = report_file.read().decode('utf-8', errors='ignore')
            sentences = [s.strip() for s in content.replace('\n', ' ').split('.') if len(s.strip()) > 15]
            
            # Find active models
            rel_model = TrainedModel.objects.filter(target_field='relation', is_active=True).first()
            risk_model = TrainedModel.objects.filter(target_field='risk', is_active=True).first()
            
            if not rel_model or not risk_model:
                messages.error(request, "Please train at least one active Relation Model and Risk Model first!")
                return redirect('analyze_report')
                
            predictions_list = []
            sdg_counts = {}
            risk_counts = {}
            relation_counts = {}
            
            # Predict top 30 sentences to avoid huge rendering overhead
            for sentence in sentences[:30]:
                pred_rel = predict(sentence, rel_model, TRAINED_MODELS_DIR)
                pred_risk = predict(sentence, risk_model, TRAINED_MODELS_DIR)
                
                rel_label = pred_rel['predicted_label']
                risk_label = pred_risk['predicted_label']
                
                # Dynamic SDG mapping
                sdg_goal = map_sdg(risk_label)
                
                sdg_counts[sdg_goal] = sdg_counts.get(sdg_goal, 0) + 1
                risk_counts[risk_label] = risk_counts.get(risk_label, 0) + 1
                relation_counts[rel_label] = relation_counts.get(rel_label, 0) + 1
                
                predictions_list.append({
                    'sentence': sentence,
                    'relation': rel_label,
                    'risk': risk_label,
                    'entity_1': pred_rel['entity_1'],
                    'entity_2': pred_rel['entity_2'],
                    'location': pred_rel['location'],
                    'sdg_goal': sdg_goal
                })
                
            report_analysis = {
                'file_name': report_file.name,
                'total_sentences': len(sentences),
                'analyzed_count': len(predictions_list),
                'predictions': predictions_list,
                'sdg_counts': sdg_counts,
                'risk_counts': risk_counts,
                'relation_counts': relation_counts,
                # Charts data
                'sdg_labels_json': json.dumps(list(sdg_counts.keys())),
                'sdg_values_json': json.dumps(list(sdg_counts.values())),
                'risk_labels_json': json.dumps(list(risk_counts.keys())),
                'risk_values_json': json.dumps(list(risk_counts.values())),
            }
        except Exception as e:
            logger.exception("Report analysis failed")
            messages.error(request, f"Failed to analyze report file: {e}")
            
    return render(request, 'climate_app/analyze_report.html', {'report_analysis': report_analysis})


# ─────────────────────────────────────────────────────────────────────────────
# Export Single Prediction report
# ─────────────────────────────────────────────────────────────────────────────

@login_required
def export_prediction(request):
    text = request.GET.get('text', '')
    pred_label = request.GET.get('label', '')
    confidence = request.GET.get('conf', '')
    target = request.GET.get('target', '')
    entity_1 = request.GET.get('entity_1', '')
    entity_2 = request.GET.get('entity_2', '')
    location = request.GET.get('location', '')
    sdg = request.GET.get('sdg', '')
    
    response = HttpResponse(content_type='text/plain')
    response['Content-Disposition'] = f'attachment; filename="climate_prediction_report.txt"'
    
    report = []
    report.append("=========================================")
    report.append("     CLIMATE SDG AI ANALYSIS REPORT      ")
    report.append("=========================================")
    report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append("[Input Document/Text]")
    report.append(text)
    report.append("")
    report.append("[ML Predictions]")
    report.append(f"- Target Task: {target}")
    report.append(f"- Predicted Value: {pred_label}")
    report.append(f"- Prediction Confidence: {float(confidence or 0):.2%}")
    report.append("")
    report.append("[NLP Custom Named Entity Recognition]")
    report.append(f"- Entity 1 (Solution/Metric): {entity_1}")
    report.append(f"- Entity 2 (Event):           {entity_2}")
    report.append(f"- Location Context:           {location}")
    report.append("")
    report.append("[Dynamic SDG Goal Mapping]")
    report.append(f"- Sustainable Development Goal: {sdg}")
    report.append("")
    report.append("=========================================")
    report.append("     Thank you for using Climate SDG AI  ")
    report.append("=========================================")
    
    response.write("\n".join(report))
    return response
