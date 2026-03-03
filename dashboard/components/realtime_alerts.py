"""
Realtime Alerts Component
=========================
Display and manage real-time alerts.
"""

import streamlit as st
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta


class RealtimeAlertsComponent:
    """
    Real-time alerts display component.
    
    Features:
        - Alert notifications
        - Priority filtering
        - Alert acknowledgment
        - Sound notifications (optional)
    """
    
    def __init__(self):
        self._initialize_session_state()
    
    def _initialize_session_state(self):
        """Initialize session state for alerts."""
        if 'alerts' not in st.session_state:
            st.session_state.alerts = []
        
        if 'acknowledged_alerts' not in st.session_state:
            st.session_state.acknowledged_alerts = set()
        
        if 'alert_sound_enabled' not in st.session_state:
            st.session_state.alert_sound_enabled = True
    
    def add_alert(self, alert: Dict[str, Any]):
        """Add a new alert."""
        alert['id'] = len(st.session_state.alerts)
        alert['timestamp'] = datetime.now().isoformat()
        st.session_state.alerts.append(alert)
    
    def acknowledge_alert(self, alert_id: int):
        """Acknowledge an alert."""
        st.session_state.acknowledged_alerts.add(alert_id)
    
    def render_alert_banner(self, alerts: List[Dict[str, Any]]):
        """Render critical alert banner at top of page."""
        critical_alerts = [
            a for a in alerts 
            if a.get('priority') == 'critical' 
            and a.get('id') not in st.session_state.acknowledged_alerts
        ]
        
        if not critical_alerts:
            return
        
        latest = critical_alerts[-1]
        
        st.markdown(f"""
        <div style="
            background: linear-gradient(90deg, #FF6B6B, #FF8E53);
            color: white;
            padding: 16px 24px;
            border-radius: 12px;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 16px;
            animation: alertPulse 2s infinite;
        ">
            <div style="font-size: 2em;">🚨</div>
            <div style="flex: 1;">
                <div style="font-weight: 700; font-size: 1.1em;">{latest.get('title', 'Critical Alert')}</div>
                <div style="font-size: 0.9em; opacity: 0.9;">{latest.get('message', '')}</div>
            </div>
            <div style="font-size: 0.8em; opacity: 0.7;">{len(critical_alerts)} active</div>
        </div>
        <style>
            @keyframes alertPulse {{
                0%, 100% {{ box-shadow: 0 0 0 0 rgba(255, 107, 107, 0.4); }}
                50% {{ box-shadow: 0 0 0 15px rgba(255, 107, 107, 0); }}
            }}
        </style>
        """, unsafe_allow_html=True)
    
    def render_alert_card(self, alert: Dict[str, Any]):
        """Render a single alert card."""
        priority = alert.get('priority', 'low')
        is_acknowledged = alert.get('id') in st.session_state.acknowledged_alerts
        
        colors = {
            'critical': {'bg': '#FF6B6B', 'border': '#FF4444'},
            'high': {'bg': '#FF9800', 'border': '#FF7700'},
            'medium': {'bg': '#FFE66D', 'border': '#FFCC00'},
            'low': {'bg': '#4CAF50', 'border': '#388E3C'}
        }
        
        color = colors.get(priority, colors['low'])
        opacity = '0.5' if is_acknowledged else '1'
        
        icon = {
            'critical': '🔴',
            'high': '🟠',
            'medium': '🟡',
            'low': '🟢'
        }.get(priority, '⚪')
        
        st.markdown(f"""
        <div style="
            background: rgba(17, 25, 40, 0.8);
            border-radius: 12px;
            border-left: 4px solid {color['border']};
            padding: 16px;
            margin-bottom: 12px;
            opacity: {opacity};
            transition: all 0.3s ease;
        " {"class='acknowledged'" if is_acknowledged else ""}>
            <div style="display: flex; align-items: flex-start; gap: 12px;">
                <span style="font-size: 1.5em;">{icon}</span>
                <div style="flex: 1;">
                    <div style="
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        margin-bottom: 8px;
                    ">
                        <span style="
                            font-weight: 600;
                            color: #e0e0e0;
                            font-size: 1.05em;
                        ">{alert.get('title', 'Alert')}</span>
                        <span style="
                            font-size: 0.75em;
                            color: #888;
                        ">{alert.get('timestamp', '')[:16]}</span>
                    </div>
                    <div style="color: #bbbbbb; font-size: 0.9em; margin-bottom: 8px;">
                        {alert.get('message', '')}
                    </div>
                    <div style="
                        display: flex;
                        gap: 8px;
                        flex-wrap: wrap;
                    ">
                        <span style="
                            background: rgba(255,255,255,0.1);
                            padding: 2px 8px;
                            border-radius: 4px;
                            font-size: 0.75em;
                            color: #999;
                        ">{alert.get('domain_id', 'Unknown')}</span>
                        <span style="
                            background: {color['bg']}22;
                            color: {color['bg']};
                            padding: 2px 8px;
                            border-radius: 4px;
                            font-size: 0.75em;
                            font-weight: 500;
                        ">{priority.upper()}</span>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        return is_acknowledged
    
    def render_alerts_panel(
        self,
        alerts: List[Dict[str, Any]],
        show_acknowledged: bool = False,
        max_items: int = 20
    ):
        """Render the alerts panel with filtering."""
        st.markdown("""
        <h3 style="color: #e0e0e0; margin-bottom: 16px;">
            🔔 Alerts Center
            <span style="
                font-size: 0.5em;
                background: #FF6B6B;
                color: white;
                padding: 4px 8px;
                border-radius: 12px;
                margin-left: 8px;
            ">{count}</span>
        </h3>
        """.format(
            count=len([a for a in alerts if a.get('id') not in st.session_state.acknowledged_alerts])
        ), unsafe_allow_html=True)
        
        # Filter controls
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            priority_filter = st.multiselect(
                "Priority",
                options=['critical', 'high', 'medium', 'low'],
                default=['critical', 'high'],
                key="alert_priority_filter"
            )
        
        with col2:
            show_ack = st.checkbox("Show Acknowledged", value=show_acknowledged)
        
        with col3:
            if st.button("✓ Acknowledge All"):
                for alert in alerts:
                    if alert.get('priority') in priority_filter:
                        self.acknowledge_alert(alert.get('id'))
        
        # Filter alerts
        filtered = alerts
        if priority_filter:
            filtered = [a for a in filtered if a.get('priority') in priority_filter]
        if not show_ack:
            filtered = [a for a in filtered if a.get('id') not in st.session_state.acknowledged_alerts]
        
        # Display alerts
        if not filtered:
            st.info("No alerts matching your filters")
        else:
            for alert in filtered[-max_items:][::-1]:
                self.render_alert_card(alert)
    
    def render_alert_summary_cards(self, alerts: List[Dict[str, Any]]):
        """Render alert summary cards by priority."""
        unacknowledged = [
            a for a in alerts 
            if a.get('id') not in st.session_state.acknowledged_alerts
        ]
        
        counts = {
            'critical': len([a for a in unacknowledged if a.get('priority') == 'critical']),
            'high': len([a for a in unacknowledged if a.get('priority') == 'high']),
            'medium': len([a for a in unacknowledged if a.get('priority') == 'medium']),
            'low': len([a for a in unacknowledged if a.get('priority') == 'low'])
        }
        
        cols = st.columns(4)
        
        configs = [
            ('🔴', 'Critical', counts['critical'], '#FF6B6B'),
            ('🟠', 'High', counts['high'], '#FF9800'),
            ('🟡', 'Medium', counts['medium'], '#FFE66D'),
            ('🟢', 'Low', counts['low'], '#4CAF50')
        ]
        
        for col, (icon, label, count, color) in zip(cols, configs):
            with col:
                st.markdown(f"""
                <div style="
                    background: {color}11;
                    border: 1px solid {color}44;
                    border-radius: 12px;
                    padding: 16px;
                    text-align: center;
                ">
                    <div style="font-size: 1.5em;">{icon}</div>
                    <div style="
                        font-size: 2em;
                        font-weight: 700;
                        color: {color};
                    ">{count}</div>
                    <div style="color: #888; font-size: 0.85em;">{label}</div>
                </div>
                """, unsafe_allow_html=True)
    
    def render_notification_settings(self):
        """Render notification settings panel."""
        with st.expander("⚙️ Notification Settings"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.checkbox(
                    "Sound notifications",
                    value=st.session_state.alert_sound_enabled,
                    key="sound_notifications"
                )
                st.checkbox("Desktop notifications", value=True, key="desktop_notifications")
            
            with col2:
                st.checkbox("Email for critical alerts", value=True, key="email_critical")
                st.checkbox("SMS for critical alerts", value=False, key="sms_critical")
            
            st.text_input("Notification email", placeholder="your@email.com", key="notif_email")
            st.text_input("Notification phone", placeholder="+201234567890", key="notif_phone")
