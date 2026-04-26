import streamlit as st
import pickle
import re
import time
import nltk
import requests
from nltk.corpus import stopwords
from datetime import datetime

try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

st.set_page_config(
    page_title="RealityCheck AI | Real-Time News You Can Trust",
    page_icon="🔍",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = pickle.load(open("models/fake_news_model_decision_tree.pkl", "rb"))
    vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))
    return model, vectorizer

model, vectorizer = load_model()

# ---------------- PREPROCESSING ----------------

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ---------------- CREDIBILITY SCORING ----------------

def get_credibility(fake_prob, real_prob):
    """
    Returns (label, emoji, css_class, description, bar_color) based on confidence thresholds.
    Fixes over-sensitive fake detection by adding an UNCERTAIN middle ground.
    """
    confidence = max(fake_prob, real_prob)

    if real_prob >= 60:
        return ("Likely Credible", "✅", "result-real",
                "This article shows characteristics of credible reporting.", "#00ff88")
    elif fake_prob >= 80:
        return ("Low Credibility", "🔴", "result-fake",
                "This article shows strong indicators of misinformation.", "#ff4444")
    elif fake_prob >= 60:
        return ("Unverified", "🟡", "result-uncertain",
                "This article has some credibility concerns. Read with caution.", "#f0a500")
    else:
        return ("Uncertain", "🤔", "result-uncertain",
                "Not enough signal to determine credibility. Verify with other sources.", "#888888")

# ---------------- HUGGING FACE SUMMARIZATION ----------------

HF_API_URL = "https://router.huggingface.co/hf-inference/models/sshleifer/distilbart-cnn-12-6"

def summarize_with_hf(text, article_title=""):
    input_text = (article_title + ". " + text)[:1000].strip()
    if not input_text:
        return "No text to summarize."
    try:
        hf_token = st.secrets.get("HF_API_KEY", "")
    except Exception:
        hf_token = ""
    headers = {"Content-Type": "application/json"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    payload = {
        "inputs": input_text,
        "parameters": {"max_length": 150, "min_length": 50, "do_sample": False},
        "options": {"wait_for_model": True}
    }
    for attempt in range(3):
        try:
            response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 503:
                if attempt < 2:
                    time.sleep(5)
                    continue
                return "HuggingFace model still loading. Try again in 30 seconds."
            if response.status_code == 401:
                return "Invalid HuggingFace API key. Check HF_API_KEY in secrets.toml"
            if response.status_code != 200:
                return f"HuggingFace returned status {response.status_code}. Try again."
            result = response.json()
            if isinstance(result, dict) and "error" in result:
                err = result["error"].lower()
                if "loading" in err or "currently loading" in err:
                    if attempt < 2:
                        time.sleep(8)
                        continue
                    return "Model warming up. Click Summarize again in 20 seconds."
                return f"HuggingFace error: {result['error']}"
            if isinstance(result, list) and result:
                summary_text = result[0].get("summary_text", "").strip()
                if summary_text:
                    sentences = re.split(r'(?<=[.!?])\s+', summary_text)
                    bullets = "\n".join(f"- {s.strip()}" for s in sentences if s.strip())
                    takeaway = sentences[0].strip() if sentences else summary_text
                    return f"{bullets}\n\nKey Takeaway: {takeaway}"
        except requests.exceptions.Timeout:
            if attempt < 2:
                continue
            return "Timed out. Model may be loading, try again in 20 seconds."
        except Exception as ex:
            return f"Error: {str(ex)}"
    return "Could not generate summary after 3 attempts. Please try again."
# ---------------- NEWS API ----------------

def fetch_news(category="general", query=None, page_size=10):
    api_key = st.secrets.get("NEWS_API_KEY", "")
    if not api_key:
        return get_mock_news(category)

    base_url = "https://newsapi.org/v2/"
    if query:
        url = f"{base_url}everything?q={query}&language=en&pageSize={page_size}&sortBy=publishedAt&apiKey={api_key}"
    else:
        url = f"{base_url}top-headlines?category={category}&language=en&pageSize={page_size}&apiKey={api_key}"

    try:
        response = requests.get(url, timeout=8)
        data = response.json()
        if data.get("status") == "ok":
            articles = data.get("articles", [])
            return [a for a in articles if a.get("title") and "[Removed]" not in a.get("title","")]
    except Exception:
        pass
    return get_mock_news(category)


def get_mock_news(category="general"):
    mock = {
        "general": [
            {
                "title": "Global Leaders Convene for Climate Summit 2025",
                "description": "World leaders gather in Geneva for a landmark climate summit aimed at accelerating net-zero commitments across major economies.",
                "content": "World leaders from over 190 nations convened in Geneva this week for the most significant climate summit since Paris 2015. The summit aims to accelerate net-zero commitments and establish binding frameworks for carbon reduction. Key topics include green hydrogen development, carbon border taxes, and adaptation funding for developing nations. Early agreements suggest a major breakthrough on methane reduction targets.",
                "source": {"name": "Global Times"},
                "publishedAt": "2025-01-15T10:00:00Z",
                "url": "#"
            },
            {
                "title": "Breakthrough in Quantum Computing Achieved by Research Team",
                "description": "Scientists announce a 1000-qubit processor capable of solving optimization problems beyond classical supercomputer capabilities.",
                "content": "A team of researchers from MIT and IBM have announced a major breakthrough in quantum computing, unveiling a 1000-qubit processor that demonstrates quantum advantage in real-world optimization problems. The chip maintained coherence times 10x longer than previous records. Industry analysts predict this could accelerate drug discovery and financial modeling applications by decades.",
                "source": {"name": "Tech Review"},
                "publishedAt": "2025-01-15T08:00:00Z",
                "url": "#"
            },
            {
                "title": "Stock Markets Reach Record Highs Amid Economic Optimism",
                "description": "Major indices closed at all-time highs as inflation data came in below expectations, boosting investor confidence.",
                "content": "Wall Street celebrated record highs across major indices as the latest Consumer Price Index data showed inflation falling to 2.1%, below the Fed's 2.5% target. The S&P 500 gained 2.3% while the Nasdaq surged 3.1% driven by tech stocks. Analysts suggest the Fed may begin cutting interest rates as early as March, fueling optimism across equity markets globally.",
                "source": {"name": "Financial Post"},
                "publishedAt": "2025-01-15T07:00:00Z",
                "url": "#"
            },
            {
                "title": "New Study Reveals Benefits of Mediterranean Diet on Brain Health",
                "description": "A decade-long study of 50,000 participants shows Mediterranean diet reduces cognitive decline risk by 35%.",
                "content": "A comprehensive 10-year study published in the New England Journal of Medicine found that adherence to a Mediterranean diet reduces the risk of cognitive decline by 35% in adults over 60. The study tracked 50,000 participants across 12 countries annually. Researchers highlight olive oil, fish, and leafy greens as key protective factors against neurodegeneration.",
                "source": {"name": "Health Wire"},
                "publishedAt": "2025-01-14T14:00:00Z",
                "url": "#"
            },
            {
                "title": "SpaceX Successfully Tests Next-Generation Starship Engine",
                "description": "The Raptor 3 engine completed a full-duration static fire test, paving the way for Mars mission hardware.",
                "content": "SpaceX has successfully completed a full-duration static fire test of its next-generation Raptor 3 engine, producing 280 tonnes of thrust — 40% more than its predecessor. The test was conducted at the Boca Chica facility in Texas, marking a critical milestone toward the Artemis lunar mission and eventual crewed Mars missions.",
                "source": {"name": "Space News"},
                "publishedAt": "2025-01-14T11:00:00Z",
                "url": "#"
            },
            {
                "title": "India Becomes World's Largest Renewable Energy Market",
                "description": "India surpasses China in new renewable energy installations for the first time, driven by massive solar expansion.",
                "content": "India has overtaken China as the world's largest installer of new renewable energy capacity in 2024, with 85 gigawatts of new solar and wind installations. The achievement was driven by the government's ambitious 500GW renewable target. The solar sector alone created over 2 million jobs.",
                "source": {"name": "Energy Monitor"},
                "publishedAt": "2025-01-13T09:00:00Z",
                "url": "#"
            },
            {
                "title": "WHO Declares End to Mpox Emergency in Africa",
                "description": "World Health Organization announces the mpox outbreak has been successfully contained after a year-long response effort.",
                "content": "The World Health Organization has officially declared the end of the mpox public health emergency in Africa following a successful year-long containment effort. Vaccination campaigns reached over 5 million people and case counts have dropped by 94% since the peak in early 2024.",
                "source": {"name": "WHO Press"},
                "publishedAt": "2025-01-12T12:00:00Z",
                "url": "#"
            },
            {
                "title": "AI Startup Raises $2 Billion to Build Humanoid Robots for Factories",
                "description": "Figure AI secures record funding to deploy 100,000 humanoid robots in manufacturing plants by 2027.",
                "content": "Figure AI has closed a $2 billion Series C funding round at a $20 billion valuation, the largest ever for a robotics company. The funding will scale manufacturing of its Figure-02 humanoid robot. Partnerships with BMW and Amazon have been announced, with deployment targets of 100,000 units by 2027.",
                "source": {"name": "TechCrunch"},
                "publishedAt": "2025-01-11T16:00:00Z",
                "url": "#"
            },
        ],
        "technology": [
            {
                "title": "Apple Announces Vision Pro 2 with Neural Processing Chip",
                "description": "The next generation spatial computer features a dedicated AI chip for real-time environment understanding.",
                "content": "Apple has announced Vision Pro 2 featuring the M4 Ultra chip and a dedicated neural processing unit that enables real-time semantic understanding of physical environments. The device can now recognize objects, read text, and translate signs in real-time without cloud connectivity.",
                "source": {"name": "9to5Mac"},
                "publishedAt": "2025-01-15T09:00:00Z",
                "url": "#"
            },
            {
                "title": "Google Gemini Ultra 2.0 Outperforms Human Experts in Medical Diagnosis",
                "description": "New benchmarks show Gemini Ultra 2.0 achieves 94% accuracy in rare disease diagnosis.",
                "content": "Google DeepMind has released Gemini Ultra 2.0 with breakthrough performance on medical reasoning benchmarks. In a blind study with 500 complex cases, the model achieved 94% diagnostic accuracy for rare diseases, compared to 87% for specialist physicians.",
                "source": {"name": "AI Journal"},
                "publishedAt": "2025-01-14T10:00:00Z",
                "url": "#"
            },
            {
                "title": "Microsoft Launches Copilot+ PCs with On-Device AI Processing",
                "description": "New Copilot+ PCs feature Neural Processing Units capable of 40+ TOPS for local AI workloads.",
                "content": "Microsoft has launched a new category of Copilot+ PCs with dedicated Neural Processing Units running at 40+ TOPS. These devices can run AI models entirely on-device without internet connectivity, enabling features like real-time translation, image generation, and semantic search across all local files.",
                "source": {"name": "The Verge"},
                "publishedAt": "2025-01-13T08:00:00Z",
                "url": "#"
            },
        ],
        "science": [
            {
                "title": "James Webb Telescope Discovers Water Signatures on Distant Exoplanet",
                "description": "JWST confirms liquid water signatures on Kepler-452b, reigniting the search for extraterrestrial life.",
                "content": "NASA's James Webb Space Telescope has detected spectroscopic signatures of liquid water on the surface of Kepler-452b, 1,400 light-years away. The discovery represents the first confirmed detection of liquid water on an exoplanet in the habitable zone. Scientists will conduct further analysis over 18 months.",
                "source": {"name": "NASA News"},
                "publishedAt": "2025-01-15T06:00:00Z",
                "url": "#"
            },
            {
                "title": "CERN Discovers New Subatomic Particle in Latest Collider Experiments",
                "description": "Physicists confirm the existence of a previously theoretical particle that could reshape our understanding of dark matter.",
                "content": "Scientists at CERN's Large Hadron Collider have confirmed the discovery of a new subatomic particle predicted by theoretical physicists in 2019. The particle, tentatively named the X(3960), exhibits properties that could help explain the nature of dark matter. The finding was confirmed with statistical significance of 5.2 sigma.",
                "source": {"name": "Physics World"},
                "publishedAt": "2025-01-14T07:00:00Z",
                "url": "#"
            },
        ],
        "health": [
            {
                "title": "mRNA Cancer Vaccine Shows 90% Efficacy in Phase 3 Trial",
                "description": "Moderna's personalized cancer vaccine prevents melanoma recurrence in 90% of high-risk patients.",
                "content": "Moderna has announced Phase 3 trial results showing its personalized mRNA cancer vaccine reduces melanoma recurrence by 90% when combined with Keytruda immunotherapy. The vaccine, customized to each patient's tumor mutations, trains the immune system to destroy cancer cells. FDA Breakthrough Therapy designation has been granted.",
                "source": {"name": "Medical News Today"},
                "publishedAt": "2025-01-14T08:00:00Z",
                "url": "#"
            },
            {
                "title": "WHO Approves First Malaria Vaccine for Large-Scale Deployment",
                "description": "The R21/Matrix-M vaccine achieves 77% efficacy and will be distributed across 28 African countries.",
                "content": "The World Health Organization has approved the R21/Matrix-M malaria vaccine for large-scale deployment across 28 African countries. The vaccine achieves 77% efficacy against clinical malaria in children under five. GAVI has committed to funding 50 million doses per year starting 2026.",
                "source": {"name": "Reuters Health"},
                "publishedAt": "2025-01-13T11:00:00Z",
                "url": "#"
            },
        ],
        "business": [
            {
                "title": "Tesla Reports Record Q4 Deliveries, Beating Wall Street Estimates",
                "description": "Tesla delivered 560,000 vehicles in Q4 2024, a 23% year-over-year increase.",
                "content": "Tesla reported record quarterly deliveries of 560,000 vehicles in Q4 2024, beating analyst consensus of 510,000 and representing a 23% year-over-year increase. The Model Y refresh accounted for 68% of deliveries. Revenue from energy storage hit a record $3.2 billion. Shares rose 8% in after-hours trading.",
                "source": {"name": "Reuters"},
                "publishedAt": "2025-01-15T07:30:00Z",
                "url": "#"
            },
            {
                "title": "Amazon Expands Same-Day Delivery to 50 New Cities Using Drone Fleet",
                "description": "Amazon Prime Air drones now cover 80 cities across the US with sub-1-hour delivery for packages under 5 lbs.",
                "content": "Amazon has expanded its Prime Air drone delivery service to 50 additional US cities, bringing total coverage to 80 metropolitan areas. Drones can deliver packages under 5 lbs within 60 minutes of ordering. The expansion follows FAA approval of autonomous beyond-visual-line-of-sight operations.",
                "source": {"name": "Bloomberg"},
                "publishedAt": "2025-01-14T09:00:00Z",
                "url": "#"
            },
        ]
    }
    return mock.get(category, mock["general"])


# ---------------- CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0d1117 50%, #0a0f1e 100%);
    color: white;
}
h1,h2,h3,h4,h5,h6 { color: white !important; }
p, span, div { color: #e6edf3; }

.stTabs [data-baseweb="tab-list"] {
    background: #0d1117;
    border-bottom: 1px solid #ffffff15;
    gap: 4px;
    padding: 0 10px;
}
.stTabs [data-baseweb="tab"] {
    color: #8892a4 !important;
    font-weight: 600;
    font-size: 14px;
    padding: 12px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #00d4ff15, #7b2ff715) !important;
    color: #00d4ff !important;
    border-bottom: 2px solid #00d4ff !important;
}

.hero { text-align: center; padding: 50px 20px 30px 20px; }
.hero-badge {
    display: inline-block;
    background: linear-gradient(90deg,#00d4ff22,#7b2ff722);
    border: 1px solid #00d4ff44;
    color: #00d4ff;
    padding: 6px 20px;
    border-radius: 50px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 2px;
    margin-bottom: 16px;
}
.hero-title {
    font-size: 64px;
    font-weight: 900;
    background: linear-gradient(135deg,#ffffff,#00d4ff,#7b2ff7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin-bottom: 12px;
}
.hero-subtitle { font-size: 17px; color: #9aa4b2; max-width: 600px; margin: auto; }

.stats-row { display: flex; justify-content: center; gap: 16px; margin-top: 24px; flex-wrap: wrap; }
.stat-card {
    background: linear-gradient(135deg,#ffffff08,#ffffff03);
    border: 1px solid #ffffff15;
    border-radius: 14px;
    padding: 16px 24px;
    text-align: center;
    min-width: 90px;
}
.stat-number {
    font-size: 26px;
    font-weight: 800;
    background: linear-gradient(135deg,#00d4ff,#7b2ff7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.stat-label { font-size: 11px; color: #8892a4; margin-top: 2px; }

.stTextArea textarea {
    background: #0d1117 !important;
    border: 1px solid #ffffff30 !important;
    border-radius: 14px !important;
    color: white !important;
    font-size: 15px !important;
    padding: 16px !important;
}
.stButton > button {
    background: linear-gradient(135deg,#00d4ff,#7b2ff7) !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    border: none !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.result-real {
    background: linear-gradient(135deg,#00ff8815,#00ff8808);
    border: 1px solid #00ff8844;
    border-radius: 20px;
    padding: 28px;
    text-align: center;
}
.result-fake {
    background: linear-gradient(135deg,#ff000015,#ff000008);
    border: 1px solid #ff000044;
    border-radius: 20px;
    padding: 28px;
    text-align: center;
}
.result-uncertain {
    background: linear-gradient(135deg,#f0a50015,#f0a50008);
    border: 1px solid #f0a50044;
    border-radius: 20px;
    padding: 28px;
    text-align: center;
}

.news-card {
    background: linear-gradient(135deg,#ffffff08,#ffffff04);
    border: 1px solid #ffffff15;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 14px;
}
.news-card:hover { border-color: #00d4ff44; }
.news-source { font-size: 11px; font-weight: 700; letter-spacing: 1.5px; color: #00d4ff; text-transform: uppercase; margin-bottom: 6px; }
.news-title { font-size: 17px; font-weight: 700; color: white; margin-bottom: 8px; line-height: 1.4; }
.news-desc { font-size: 13px; color: #9aa4b2; line-height: 1.6; margin-bottom: 10px; }
.news-date { font-size: 11px; color: #5a6478; }
.badge-cat {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    background: #7b2ff720;
    border: 1px solid #7b2ff740;
    color: #c084fc;
    margin-left: 8px;
}

.summary-box {
    background: linear-gradient(135deg, #00d4ff08, #7b2ff708);
    border: 1px solid #00d4ff30;
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 10px;
    font-size: 14px;
    line-height: 1.8;
    color: #d0e4ff;
}
.summary-title { font-size: 11px; font-weight: 700; letter-spacing: 1.5px; color: #00d4ff; text-transform: uppercase; margin-bottom: 8px; }

.reader-content {
    background: #0d1117;
    border: 1px solid #ffffff20;
    border-radius: 16px;
    padding: 28px;
    max-height: 420px;
    overflow-y: auto;
    line-height: 1.9;
    color: #c9d1d9;
}

.stTextInput input {
    background: #0d1117 !important;
    border: 1px solid #ffffff25 !important;
    border-radius: 10px !important;
    color: white !important;
}
.stSelectbox > div > div {
    background: #0d1117 !important;
    border: 1px solid #ffffff25 !important;
    border-radius: 10px !important;
    color: white !important;
}

.footer {
    text-align: center;
    padding: 40px 20px;
    color: #8892a4;
    font-size: 13px;
    border-top: 1px solid #ffffff10;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <div class="hero-badge">Machine Learning Powered • Real-time News • Free AI</div>
    <div class="hero-title">RealityCheck AI</div>
    <div class="hero-subtitle">
        Fake News Detection • Daily News Feed • AI Summarization • News Reader
    </div>
</div>
<div class="stats-row">
    <div class="stat-card"><div class="stat-number">98.8%</div><div class="stat-label">Accuracy</div></div>
    <div class="stat-card"><div class="stat-number">44K+</div><div class="stat-label">Articles Trained</div></div>
    <div class="stat-card"><div class="stat-number">3</div><div class="stat-label">Models Tested</div></div>
    <div class="stat-card"><div class="stat-number">&lt;1s</div><div class="stat-label">Detection Time</div></div>
    <div class="stat-card"><div class="stat-number">Live</div><div class="stat-label">News Feed</div></div>
</div>
""", unsafe_allow_html=True)

st.write("")

# ===================== TABS =====================

tab1, tab2, tab3 = st.tabs(["🔍 Fake News Detector", "📰 Daily News Feed", "📖 News Reader"])

# ========================================================
# TAB 1 — FAKE NEWS DETECTOR
# ========================================================

with tab1:
    st.write("")
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("### Paste News Article")

        example_news = "Scientists have discovered a new vaccine that could prevent future pandemics by targeting multiple virus strains simultaneously using mRNA technology."

        if "news_text" not in st.session_state:
            st.session_state.news_text = ""

        if st.button("📋 Use Example News", key="example_btn"):
            st.session_state.news_text = example_news

        news_text = st.text_area(
            "",
            height=280,
            value=st.session_state.news_text,
            placeholder="Paste any news article here to check if it's real or fake...",
            key="detector_input"
        )

        analyze_btn = st.button("🔍 Analyze Article", key="analyze_btn")

    with col2:
        st.markdown("### Prediction Result")

        if analyze_btn:
            if news_text.strip() == "":
                st.warning("Please enter a news article to analyze.")
            else:
                with st.spinner("Analyzing article..."):
                    time.sleep(0.6)
                    processed = preprocess(news_text)
                    vectorized = vectorizer.transform([processed])
                    prediction = model.predict(vectorized)[0]
                    probabilities = model.predict_proba(vectorized)[0]
                    fake_prob = round(probabilities[0] * 100, 2)
                    real_prob = round(probabilities[1] * 100, 2)

                label, emoji, css_class, desc, bar_color = get_credibility(fake_prob, real_prob)
                confidence = max(fake_prob, real_prob)

                st.markdown(f"""
                <div class="{css_class}">
                    <h2>{emoji} {label}</h2>
                    <p>{desc}</p>
                </div>
                """, unsafe_allow_html=True)
                st.progress(confidence / 100)
                st.write(f"Confidence: **{confidence}%**")

                # Credibility breakdown
                st.markdown(f"""
                <div style="display:flex;gap:10px;margin-top:10px">
                    <div style="flex:1;background:#00ff8815;border:1px solid #00ff8830;
                        border-radius:10px;padding:12px;text-align:center">
                        <div style="font-size:18px;font-weight:800;color:#00ff88">{real_prob}%</div>
                        <div style="font-size:11px;color:#8892a4">Credible Score</div>
                    </div>
                    <div style="flex:1;background:#ff444415;border:1px solid #ff444430;
                        border-radius:10px;padding:12px;text-align:center">
                        <div style="font-size:18px;font-weight:800;color:#ff4444">{fake_prob}%</div>
                        <div style="font-size:11px;color:#8892a4">Misinformation Score</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.write("")
                if st.button("✨ Summarize with AI", key="summarize_detected"):
                    with st.spinner("Summarizing via HuggingFace..."):
                        summary = summarize_with_hf(news_text)
                    if summary:
                        st.markdown(f"""
                        <div class="summary-box">
                            <div class="summary-title">✨ AI Summary</div>
                            {summary.replace(chr(10), '<br>')}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.info("Add HF_API_KEY to .streamlit/secrets.toml to enable AI summarization.")

    st.write("")
    st.markdown("---")
    st.write("### ⚙️ How It Works")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.write("**1️⃣ Paste Article**")
        st.write("Input any news article or text")
    with c2:
        st.write("**2️⃣ Preprocessing**")
        st.write("Lowercase + punctuation removal + stopword filtering")
    with c3:
        st.write("**3️⃣ TF-IDF Vectorization**")
        st.write("Text converted to numerical feature vectors")
    with c4:
        st.write("**4️⃣ Decision Tree**")
        st.write("ML model classifies as Real or Fake")

# ========================================================
# TAB 2 — DAILY NEWS FEED
# ========================================================

with tab2:
    st.write("")
    st.markdown("### 📰 Today's News Feed")
    st.caption(f"Updated: {datetime.now().strftime('%B %d, %Y • %H:%M')}")

    ctrl1, ctrl2, ctrl3 = st.columns([2, 1.5, 1])
    with ctrl1:
        search_query = st.text_input("", placeholder="🔎 Search news topics...", key="news_search", label_visibility="collapsed")
    with ctrl2:
        category = st.selectbox("", options=["general","technology","science","health","business"],
            format_func=lambda x: {"general":"🌍 General","technology":"💻 Technology",
                                    "science":"🔬 Science","health":"❤️ Health","business":"📈 Business"}[x],
            key="news_category", label_visibility="collapsed")
    with ctrl3:
        st.button("🔄 Refresh", key="refresh_news")

    st.write("")

    articles = fetch_news(query=search_query if search_query else None, category=category)

    if not articles:
        st.info("No articles found. Try a different search or category.")
    else:
        for idx, article in enumerate(articles):
            title       = article.get("title", "Untitled") or "Untitled"
            description = article.get("description", "") or ""
            content     = article.get("content", "") or description
            source      = article.get("source", {}).get("name", "Unknown")
            pub_date    = article.get("publishedAt", "")
            url         = article.get("url", "#")

            try:
                dt = datetime.strptime(pub_date, "%Y-%m-%dT%H:%M:%SZ")
                formatted_date = dt.strftime("%b %d, %Y • %H:%M UTC")
            except Exception:
                formatted_date = pub_date

            st.markdown(f"""
            <div class="news-card">
                <div class="news-source">{source}<span class="badge-cat">{category}</span></div>
                <div class="news-title">{title}</div>
                <div class="news-desc">{description}</div>
                <div class="news-date">🕐 {formatted_date}</div>
            </div>
            """, unsafe_allow_html=True)

            b1, b2, b3, b4 = st.columns([1, 1, 1, 3])

            with b1:
                if st.button("✨ Summarize", key=f"sum_{idx}"):
                    st.session_state[f"show_sum_{idx}"] = True
                    st.session_state[f"sum_text_{idx}"] = None

            with b2:
                if st.button("🔍 Check Fake", key=f"fake_{idx}"):
                    st.session_state[f"show_fake_{idx}"] = True

            with b3:
                # Open original article URL in new tab
                if url and url != "#":
                    st.markdown(
                        f'''<a href="{url}" target="_blank" style="
                            display:inline-block;
                            background:linear-gradient(135deg,#00d4ff,#7b2ff7);
                            color:white;
                            font-weight:700;
                            border-radius:10px;
                            padding:10px 20px;
                            font-size:14px;
                            text-decoration:none;
                            margin-top:2px;
                        ">📰 Read Article</a>''',
                        unsafe_allow_html=True
                    )
                else:
                    if st.button("📖 Read", key=f"read_{idx}"):
                        st.session_state["reader_article"] = {
                            "title": title, "source": source,
                            "date": formatted_date,
                            "content": content, "description": description
                        }
                        st.info("✅ Loaded! Switch to the **📖 News Reader** tab.")

            # Summary
            if st.session_state.get(f"show_sum_{idx}"):
                if st.session_state.get(f"sum_text_{idx}") is None:
                    with st.spinner("Summarizing via HuggingFace..."):
                        txt = content if len(content) > 100 else description
                        s = summarize_with_hf(txt, title)
                    st.session_state[f"sum_text_{idx}"] = s or "Summary unavailable. Add HF_API_KEY to .streamlit/secrets.toml"

                st.markdown(f"""
                <div class="summary-box">
                    <div class="summary-title">✨ AI Summary</div>
                    {st.session_state[f"sum_text_{idx}"].replace(chr(10), '<br>')}
                </div>
                """, unsafe_allow_html=True)

            # Fake check
            if st.session_state.get(f"show_fake_{idx}"):
                chk = preprocess((title + " " + description)[:500])
                vec = vectorizer.transform([chk])
                probs = model.predict_proba(vec)[0]
                fp = round(probs[0]*100, 2)
                rp = round(probs[1]*100, 2)
                label, emoji, css_class, desc, _ = get_credibility(fp, rp)
                confidence = max(fp, rp)
                if css_class == "result-real":
                    st.success(f"{emoji} {label} — Credible Score: {rp}% | Misinfo Score: {fp}%")
                elif css_class == "result-fake":
                    st.error(f"{emoji} {label} — Credible Score: {rp}% | Misinfo Score: {fp}%")
                else:
                    st.warning(f"{emoji} {label} — Credible Score: {rp}% | Misinfo Score: {fp}%")
                st.session_state[f"show_fake_{idx}"] = False

            st.markdown("<div style='height:2px'></div>", unsafe_allow_html=True)


# ========================================================
# TAB 3 — NEWS READER
# ========================================================

with tab3:
    import streamlit.components.v1 as components

    st.write("")
    st.markdown("### 📖 News Reader")

    article = st.session_state.get("reader_article", None)

    if article is None:
        st.info("👆 Paste any article text below, or click **📖 Read** on articles in the News Feed tab.")
        st.write("")
        manual_title = st.text_input("Article Title (optional)", placeholder="Enter title...", key="reader_title")
        manual_text  = st.text_area("Paste Article Text", height=200, placeholder="Paste full article here...", key="reader_text")

        if st.button("📖 Load Article", key="load_manual"):
            if manual_text.strip():
                st.session_state["reader_article"] = {
                    "title": manual_title or "Custom Article",
                    "source": "Manual Entry",
                    "date": datetime.now().strftime("%b %d, %Y"),
                    "content": manual_text,
                    "description": ""
                }
                st.rerun()
            else:
                st.warning("Please paste some article text first.")
    else:
        art_content = article.get("content") or article.get("description") or ""
        art_title   = article.get("title", "")
        art_source  = article.get("source", "")
        art_date    = article.get("date", "")

        r1, r2 = st.columns([2, 1])

        with r1:
            st.markdown(f"""
            <div style="margin-bottom:6px">
                <span style="font-size:11px;font-weight:700;letter-spacing:1.5px;color:#00d4ff;text-transform:uppercase">{art_source}</span>
            </div>
            <div style="font-size:24px;font-weight:800;color:white;line-height:1.3;margin-bottom:8px">{art_title}</div>
            <div style="font-size:12px;color:#5a6478;margin-bottom:16px">🕐 {art_date}</div>
            """, unsafe_allow_html=True)

            font_map = {"Small (14px)": "14px", "Normal (16px)": "16px", "Large (18px)": "18px", "Extra Large (20px)": "20px"}
            font_sel = st.selectbox("Font Size", list(font_map.keys()), index=1, key="reader_font")
            font_sz  = font_map[font_sel]

            safe_content = art_content.replace("<", "&lt;").replace(">", "&gt;")

            tts_html = f"""<!DOCTYPE html>
<html>
<head>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; font-family:Inter,sans-serif; }}
body {{ background:#0d1117; color:#c9d1d9; padding:0; }}
.controls {{ display:flex; gap:10px; margin-bottom:14px; flex-wrap:wrap; }}
.btn {{ padding:10px 22px; border-radius:8px; border:none; cursor:pointer; font-weight:700; font-size:14px; transition:opacity 0.2s; }}
.btn:hover {{ opacity:0.8; }}
.btn-play  {{ background:linear-gradient(135deg,#00d4ff,#7b2ff7); color:white; }}
.btn-pause {{ background:rgba(255,255,255,0.1); color:#e6edf3; border:1px solid rgba(255,255,255,0.15) !important; }}
.btn-stop  {{ background:rgba(255,255,255,0.1); color:#e6edf3; border:1px solid rgba(255,255,255,0.15) !important; }}
.status {{ font-size:12px; color:#5a6478; margin-bottom:12px; height:18px; }}
.status.playing {{ color:#00d4aa; }}
.status.paused  {{ color:#f0a500; }}
.article-box {{ background:#111827; border:1px solid rgba(255,255,255,0.08); border-radius:14px; padding:22px 26px; max-height:360px; overflow-y:auto; font-size:{font_sz}; line-height:1.9; color:#c9d1d9; }}
.article-box::-webkit-scrollbar {{ width:6px; }}
.article-box::-webkit-scrollbar-thumb {{ background:rgba(255,255,255,0.12); border-radius:3px; }}
</style>
</head>
<body>
<div class="controls">
  <button class="btn btn-play"  onclick="ttsPlay()">&#9654; Play</button>
  <button class="btn btn-pause" onclick="ttsPause()">&#9646;&#9646; Pause</button>
  <button class="btn btn-stop"  onclick="ttsStop()">&#9632; Stop</button>
</div>
<div class="status" id="st">Ready to read</div>
<div class="article-box" id="txt">{safe_content}</div>
<script>
var syn = window.speechSynthesis;
var utt = null;
var el  = document.getElementById('st');
function setS(m,c){{ el.textContent=m; el.className='status '+(c||''); }}
function ttsPlay(){{
  if(syn.paused){{ syn.resume(); setS('Playing...','playing'); return; }}
  if(syn.speaking) syn.cancel();
  var t = document.getElementById('txt').innerText;
  if(!t.trim()){{ setS('No text.',''); return; }}
  utt = new SpeechSynthesisUtterance(t);
  utt.rate=0.92; utt.pitch=1.0; utt.volume=1.0;
  utt.onstart =function(){{ setS('Reading aloud...','playing'); }};
  utt.onpause =function(){{ setS('Paused','paused'); }};
  utt.onresume=function(){{ setS('Playing...','playing'); }};
  utt.onend   =function(){{ setS('Finished reading',''); }};
  utt.onerror =function(e){{ setS('Error: '+e.error,''); }};
  syn.speak(utt);
  setS('Starting...','playing');
}}
function ttsPause(){{ if(syn.speaking&&!syn.paused){{ syn.pause(); setS('Paused','paused'); }} }}
function ttsStop(){{ syn.cancel(); setS('Stopped',''); }}
window.addEventListener('beforeunload',function(){{ syn.cancel(); }});
</script>
</body></html>"""

            components.html(tts_html, height=490, scrolling=False)

            st.write("")
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("🔍 Check Credibility", key="reader_fake"):
                    chk  = preprocess((art_title + " " + art_content)[:600])
                    vec  = vectorizer.transform([chk])
                    probs= model.predict_proba(vec)[0]
                    fp = round(probs[0]*100, 2)
                    rp = round(probs[1]*100, 2)
                    label, emoji, css_class, desc, _ = get_credibility(fp, rp)
                    if css_class == "result-real":
                        st.success(f"{emoji} {label} — Credible: {rp}% | Misinfo: {fp}%")
                    elif css_class == "result-fake":
                        st.error(f"{emoji} {label} — Credible: {rp}% | Misinfo: {fp}%")
                    else:
                        st.warning(f"{emoji} {label} — Credible: {rp}% | Misinfo: {fp}%")
            with rc2:
                if st.button("✕ Clear Article", key="clear_reader"):
                    del st.session_state["reader_article"]
                    for k in ["reader_summary", "reader_check_result"]:
                        st.session_state.pop(k, None)
                    st.rerun()

        with r2:
            st.markdown("### ✨ AI Summary")
            if st.button("Generate Summary", key="reader_summary_btn"):
                with st.spinner("Summarizing via HuggingFace..."):
                    s = summarize_with_hf(art_content, art_title)
                st.session_state["reader_summary"] = s or "Summary unavailable. Add HF_API_KEY to .streamlit/secrets.toml"

            if "reader_summary" in st.session_state:
                st.markdown(f"""
                <div class="summary-box">
                    <div class="summary-title">✨ Key Points</div>
                    {st.session_state["reader_summary"].replace(chr(10), "<br>")}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background:#ffffff06;border:1px solid #ffffff15;border-radius:14px;
                    padding:20px;text-align:center;color:#5a6478;font-size:14px">
                    Click "Generate Summary" for AI-powered key points.
                </div>
                """, unsafe_allow_html=True)

            st.write("")
            st.markdown("### 🎛️ Reader Guide")
            st.markdown("""
            <div style="background:#ffffff06;border:1px solid #ffffff15;border-radius:12px;
                padding:16px;font-size:13px;color:#9aa4b2">
                <p><strong style="color:#00d4ff">▶ Play</strong> — Start reading aloud</p>
                <p><strong style="color:#f0a500">⏸ Pause</strong> — Pause at current position</p>
                <p><strong style="color:#8892a4">⏹ Stop</strong> — Stop and reset</p>
                <p style="margin-top:10px;font-size:12px;color:#5a6478">
                    Works best in Chrome and Edge browsers.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ===================== FOOTER =====================

st.markdown("""
<div class="footer">
    <strong>RealityCheck AI</strong> — Python • Scikit-learn • NLTK • Streamlit • HuggingFace<br>
    <span style="font-size:12px;margin-top:6px;display:block">
        Models: Naive Bayes (93.4%) • Decision Tree (99.7%) • Logistic Regression (98.8% ✓)
    </span>
    <span style="font-size:11px;color:#3d4554;margin-top:4px;display:block">
        News: NewsAPI.org • Summarization: HuggingFace facebook/bart-large-cnn (Free)
    </span>
</div>
""", unsafe_allow_html=True)