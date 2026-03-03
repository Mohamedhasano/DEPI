"""
Live Metrics Component
======================
Real-time metrics display with auto-refresh.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json


class LiveMetricsComponent:
    """
    Live metrics display with real-time updates.
    
    Features:
        - Auto-refreshing metrics
        - Animated counters
        - Live charts
        - Status indicators
    """
    
    def __init__(self, refresh_interval: int = 5):
        self.refresh_interval = refresh_interval
        self._initialize_session_state()
    
    def _initialize_session_state(self):
        """Initialize session state for live data."""
        if 'live_metrics_history' not in st.session_state:
            st.session_state.live_metrics_history = []
        
        if 'last_update' not in st.session_state:
            st.session_state.last_update = datetime.now()
        
        if 'connected_clients' not in st.session_state:
            st.session_state.connected_clients = 0
    
    def render_connection_status(self, is_connected: bool = True):
        """Render WebSocket connection status."""
        if is_connected:
            st.markdown("""
            <div style="
                display: flex;
                align-items: center;
                gap: 8px;
                padding: 8px 16px;
                background: rgba(76, 175, 80, 0.1);
                border-radius: 20px;
                border: 1px solid rgba(76, 175, 80, 0.3);
            ">
                <span style="
                    width: 10px;
                    height: 10px;
                    background: #4CAF50;
                    border-radius: 50%;
                    animation: pulse 2s infinite;
                "></span>
                <span style="color: #4CAF50; font-size: 0.9em;">Connected • Live Updates Active</span>
            </div>
            <style>
                @keyframes pulse {
                    0% { opacity: 1; transform: scale(1); }
                    50% { opacity: 0.5; transform: scale(1.2); }
                    100% { opacity: 1; transform: scale(1); }
                }
            </style>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="
                display: flex;
                align-items: center;
                gap: 8px;
                padding: 8px 16px;
                background: rgba(255, 107, 107, 0.1);
                border-radius: 20px;
                border: 1px solid rgba(255, 107, 107, 0.3);
            ">
                <span style="
                    width: 10px;
                    height: 10px;
                    background: #FF6B6B;
                    border-radius: 50%;
                "></span>
                <span style="color: #FF6B6B; font-size: 0.9em;">Disconnected • Reconnecting...</span>
            </div>
            """, unsafe_allow_html=True)
    
    def render_live_counter(
        self,
        value: int,
        label: str,
        label_ar: str,
        icon: str = "📊",
        color: str = "#667eea",
        trend: Optional[float] = None
    ):
        """Render an animated counter with trend indicator."""
        trend_html = ""
        if trend is not None:
            trend_icon = "↑" if trend > 0 else "↓" if trend < 0 else "→"
            trend_color = "#4CAF50" if trend > 0 else "#FF6B6B" if trend < 0 else "#999"
            trend_html = f"""
            <div style="
                font-size: 0.8em;
                color: {trend_color};
                margin-top: 5px;
            ">
                {trend_icon} {abs(trend):.1f}%
            </div>
            """
        
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
            border-radius: 16px;
            padding: 24px;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
            transition: all 0.3s ease;
            cursor: pointer;
        " onmouseover="this.style.transform='translateY(-5px)'" 
           onmouseout="this.style.transform='translateY(0)'">
            <div style="font-size: 2em; margin-bottom: 10px;">{icon}</div>
            <div style="
                font-family: 'JetBrains Mono', monospace;
                font-size: 2.5em;
                font-weight: 700;
                background: linear-gradient(45deg, {color}, {color}99);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            ">{value:,}</div>
            <div style="color: #bbbbbb; font-size: 0.9em; margin-top: 8px;">{label}</div>
            <div style="color: #888888; font-size: 0.8em; font-family: 'Tajawal', sans-serif;">{label_ar}</div>
            {trend_html}
        </div>
        """, unsafe_allow_html=True)
    
    def render_live_gauge(
        self,
        value: float,
        title: str,
        max_value: float = 100,
        thresholds: Dict[str, float] = None
    ):
        """Render a live gauge chart."""
        if thresholds is None:
            thresholds = {'low': 30, 'medium': 60, 'high': 80}
        
        # Determine color based on value
        if value < thresholds['low']:
            color = "#4CAF50"
        elif value < thresholds['medium']:
            color = "#FFC107"
        elif value < thresholds['high']:
            color = "#FF9800"
        else:
            color = "#FF5722"
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=value,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': title, 'font': {'size': 16, 'color': '#e0e0e0'}},
            number={'font': {'size': 40, 'color': color}},
            gauge={
                'axis': {'range': [0, max_value], 'tickcolor': '#666'},
                'bar': {'color': color},
                'bgcolor': 'rgba(255,255,255,0.1)',
                'borderwidth': 2,
                'bordercolor': 'rgba(255,255,255,0.2)',
                'steps': [
                    {'range': [0, thresholds['low']], 'color': 'rgba(76, 175, 80, 0.2)'},
                    {'range': [thresholds['low'], thresholds['medium']], 'color': 'rgba(255, 193, 7, 0.2)'},
                    {'range': [thresholds['medium'], thresholds['high']], 'color': 'rgba(255, 152, 0, 0.2)'},
                    {'range': [thresholds['high'], max_value], 'color': 'rgba(255, 87, 34, 0.2)'}
                ],
                'threshold': {
                    'line': {'color': 'white', 'width': 4},
                    'thickness': 0.75,
                    'value': value
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#e0e0e0'},
            height=250,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_live_sparkline(
        self,
        data: List[float],
        title: str,
        color: str = "#667eea"
    ):
        """Render a live sparkline chart."""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=data,
            mode='lines',
            line=dict(color=color, width=2),
            fill='tozeroy',
            fillcolor=f'{color}22'
        ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=14, color='#e0e0e0')),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            height=100,
            margin=dict(l=0, r=0, t=30, b=0),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_predictions_stream(
        self,
        predictions: List[Dict[str, Any]],
        max_items: int = 10
    ):
        """Render live predictions stream."""
        st.markdown("""
        <div style="
            background: rgba(17, 25, 40, 0.7);
            border-radius: 12px;
            padding: 16px;
            border: 1px solid rgba(255,255,255,0.1);
        ">
            <h4 style="margin: 0 0 12px 0; color: #e0e0e0;">🔴 Live Predictions Stream</h4>
        </div>
        """, unsafe_allow_html=True)
        
        predictions = predictions[-max_items:][::-1]  # Show latest first
        
        for pred in predictions:
            risk_color = {
                'high': '#FF6B6B',
                'medium': '#FFE66D',
                'low': '#4ECDC4'
            }.get(pred.get('risk_level', 'low'), '#4ECDC4')
            
            st.markdown(f"""
            <div style="
                display: flex;
                align-items: center;
                gap: 12px;
                padding: 12px;
                margin: 8px 0;
                background: rgba(255,255,255,0.03);
                border-radius: 8px;
                border-left: 3px solid {risk_color};
            ">
                <div style="
                    width: 8px;
                    height: 8px;
                    background: {risk_color};
                    border-radius: 50%;
                    animation: blink 1s infinite;
                "></div>
                <div style="flex: 1;">
                    <div style="font-weight: 500; color: #e0e0e0;">
                        {pred.get('entity_id', 'Unknown')}
                    </div>
                    <div style="font-size: 0.8em; color: #888;">
                        {pred.get('domain_id', '')} • {pred.get('timestamp', '')}
                    </div>
                </div>
                <div style="
                    background: {risk_color}22;
                    color: {risk_color};
                    padding: 4px 12px;
                    border-radius: 20px;
                    font-size: 0.85em;
                    font-weight: 600;
                ">
                    {pred.get('probability', 0):.1%}
                </div>
            </div>
            <style>
                @keyframes blink {{
                    0%, 100% {{ opacity: 1; }}
                    50% {{ opacity: 0.3; }}
                }}
            </style>
            """, unsafe_allow_html=True)
    
    def render_activity_feed(
        self,
        activities: List[Dict[str, Any]],
        max_items: int = 5
    ):
        """Render recent activity feed."""
        st.markdown("""
        <h4 style="color: #e0e0e0; margin-bottom: 12px;">📋 Recent Activity</h4>
        """, unsafe_allow_html=True)
        
        for activity in activities[-max_items:][::-1]:
            activity_type = activity.get('type', 'info')
            icon = {
                'prediction': '🎯',
                'alert': '🚨',
                'model': '🤖',
                'system': '⚙️'
            }.get(activity_type, 'ℹ️')
            
            st.markdown(f"""
            <div style="
                display: flex;
                gap: 12px;
                padding: 10px;
                border-bottom: 1px solid rgba(255,255,255,0.05);
            ">
                <span style="font-size: 1.2em;">{icon}</span>
                <div style="flex: 1;">
                    <div style="color: #e0e0e0; font-size: 0.9em;">{activity.get('message', '')}</div>
                    <div style="color: #666; font-size: 0.75em;">{activity.get('time', '')}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    def render_auto_refresh_controls(self):
        """Render auto-refresh toggle and interval controls."""
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            auto_refresh = st.toggle("Auto Refresh", value=True, key="auto_refresh_toggle")
        
        with col2:
            interval = st.selectbox(
                "Interval",
                options=[5, 10, 30, 60],
                format_func=lambda x: f"{x}s",
                key="refresh_interval",
                disabled=not auto_refresh
            )
        
        with col3:
            if st.button("🔄 Refresh Now", key="manual_refresh"):
                st.rerun()
        
        if auto_refresh:
            time_since_update = (datetime.now() - st.session_state.last_update).seconds
            if time_since_update >= interval:
                st.session_state.last_update = datetime.now()
                st.rerun()
        
        return auto_refresh, interval
