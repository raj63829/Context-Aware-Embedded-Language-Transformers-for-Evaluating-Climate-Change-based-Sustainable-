from django.urls import path
from . import views

urlpatterns = [
    path('',              views.landing,       name='landing'),
    path('register/',     views.register_view, name='register'),
    path('login/',        views.login_view,    name='login'),
    path('logout/',       views.logout_view,   name='logout'),

    path('dashboard/',    views.dashboard,     name='dashboard'),
    path('train/',        views.train_view,    name='train'),

    path('models/',                   views.model_list,   name='model_list'),
    path('models/<int:pk>/',          views.model_detail, name='model_detail'),
    path('models/<int:pk>/delete/',   views.delete_model, name='delete_model'),

    path('predict/',      views.predict_view,  name='predict'),

    # New Features
    path('upload-dataset/',  views.upload_dataset,  name='upload_dataset'),
    path('knowledge-graph/', views.knowledge_graph, name='knowledge_graph'),
    path('analyze-report/',  views.analyze_report,  name='analyze_report'),
    path('export-prediction/', views.export_prediction, name='export_prediction'),

    # JSON API
    path('api/models/<int:pk>/metrics/', views.api_model_metrics, name='api_model_metrics'),
]
