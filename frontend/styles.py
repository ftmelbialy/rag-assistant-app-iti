"""Custom CSS. Base colours are set in .streamlit/config.toml."""

CSS = """
<style>
.block-container { max-width: 1100px; padding-top: 3.5rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #101C30; border-right: 1px solid #263B55; }

.hero {
    background: linear-gradient(120deg, #123C4B, #292653);
    border: 1px solid #376078; border-radius: 22px;
    padding: 32px 35px; margin-bottom: 24px;
}
.hero .tag { color: #5EEAD4; font-size: 13px; font-weight: 800; letter-spacing: 2px; }
.hero h1 { color: #FFFFFF; font-size: clamp(26px, 3vw, 40px); margin: 8px 0; padding: 0; }
.hero p { color: #D0DFED; margin: 0; }

.card {
    background: #17263D; border: 1px solid #304762; border-radius: 16px;
    padding: 16px 18px; margin-bottom: 12px;
}
.card .title { color: #5EEAD4; font-weight: 700; margin-bottom: 4px; }
.card .body { color: #CBD5E1; font-size: 14px; }
.section { color: #5EEAD4; font-size: 20px; font-weight: 800; margin: 18px 0 12px; }

[data-testid="stChatMessage"] {
    background: #17263D; border: 1px solid #304762;
    border-radius: 18px; padding: 18px; margin-bottom: 6px;
}
[data-testid="stExpander"] details { background: #101D31; border-color: #3A5874; border-radius: 13px; }
[data-testid="stExpander"] summary { color: #5EEAD4; }
.source {
    border-left: 3px solid #14B8A6; background: #17263D; border-radius: 6px;
    padding: 8px 12px; margin-bottom: 8px; font-size: 13px; color: #CBD5E1;
    overflow-wrap: anywhere;
}

.stButton > button {
    background: linear-gradient(110deg, #0D9488, #6366F1);
    color: #FFFFFF; border: none; border-radius: 12px; font-weight: 700;
    min-height: 3rem;
}
.stButton > button:hover { color: #FFFFFF; filter: brightness(1.15); }

@media (max-width: 768px) { .hero { padding: 22px; } }
</style>
"""
