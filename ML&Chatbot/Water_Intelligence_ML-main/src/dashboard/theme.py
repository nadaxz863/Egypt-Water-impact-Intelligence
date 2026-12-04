"""Colour palette and typography sampled (k-means on hue-filtered pixels) from the Power BI dashboard reference images.

Sampled values: sidebar/header navy #0A4169/#034A7D, card sky #DAEEFC/#B8E1FB, bar teal #08799A, line gold #E2A33D,
title gold-brown #B57D1B, KPI number navy #062B52, cyan #16B8D4, green #449476, sand #C1C0A4.
"""
NAVY_DEEP = "#0A4169"      # sidebar / header
NAVY_TEXT = "#062B52"      # KPI numbers, body text
BLUE = "#1477B1"           # links, accents
TEAL = "#08799A"           # primary data colour (bars)
CYAN = "#16B8D4"           # secondary data colour
SKY_MID = "#7FC2E3"
SKY = "#DAEEFC"            # card / page tint
SKY_DEEP = "#B8E1FB"       # page background
GOLD = "#E2A33D"           # lines, active nav
GOLD_DARK = "#B57D1B"      # card titles
GREEN = "#449476"
SAND = "#C1C0A4"
SLATE = "#4F7EA0"
FONT = "Segoe UI, Inter, Helvetica Neue, Arial, sans-serif"
SERIES = [TEAL, GOLD, CYAN, GREEN, NAVY_DEEP, SKY_MID, GOLD_DARK]

NAV = [  # (key, label, icon) - same order as the Power BI navigation bar
    ("overview", "Overview", "🏠"),
    ("water", "Water", "💧"),
    ("agriculture", "Agriculture", "🌿"),
    ("energy", "Energy", "⚡"),
    ("climate", "Climate", "⛅"),
    ("economy", "Economy", "📈"),
    ("trade", "Trade", "🤝"),
    ("ai", "AI & Insights", "🔲"),
]
