import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "telco_churn_model.pkl"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* -------------------------------------------------------
       MAIN PAGE
    ------------------------------------------------------- */

    .main {
        padding-top: 1rem;
    }


    /* -------------------------------------------------------
       SIDEBAR
    ------------------------------------------------------- */

    [data-testid="stSidebar"] {
        min-width: 250px;
        max-width: 250px;
    }


    /* -------------------------------------------------------
       TITLE
    ------------------------------------------------------- */

    .title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 16px;
        color: #777;
        margin-bottom: 25px;
    }


    /* -------------------------------------------------------
       SECTION CARD
    ------------------------------------------------------- */

    .section-card {
        padding: 18px;
        border-radius: 15px;
        border: 1px solid #e0e0e0;
        background-color: white;
        margin-bottom: 18px;
    }


    /* -------------------------------------------------------
       RESULT CARD
    ------------------------------------------------------- */

    .result-card {
        padding: 25px;
        border-radius: 18px;
        border: 1px solid #dddddd;
        background-color: white;
        margin-top: 20px;
        margin-bottom: 20px;
        text-align: center;
    }


    /* -------------------------------------------------------
       CHURN RESULT
    ------------------------------------------------------- */

    .churn-result {
        padding: 25px;
        border-radius: 18px;
        background-color: #ffe5e5;
        border: 1px solid #ffb3b3;
        text-align: center;
        margin: 15px 0;
    }


    /* -------------------------------------------------------
       NO CHURN RESULT
    ------------------------------------------------------- */

    .no-churn-result {
        padding: 25px;
        border-radius: 18px;
        background-color: #e3f7ed;
        border: 1px solid #a8dfc3;
        text-align: center;
        margin: 15px 0;
    }


    /* -------------------------------------------------------
       INFO CARD
    ------------------------------------------------------- */

    .info-card {
        padding: 18px;
        border-radius: 15px;
        background-color: #f7f9fc;
        border: 1px solid #e1e5eb;
        margin-bottom: 15px;
    }


    /* -------------------------------------------------------
       FOOTER
    ------------------------------------------------------- */

    .footer {
        text-align: center;
        color: #777;
        padding: 20px;
    }


    /* -------------------------------------------------------
       SIDEBAR TITLE
    ------------------------------------------------------- */

    .sidebar-title {
        font-size: 25px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }


    .sidebar-subtitle {
        text-align: center;
        color: #777;
        font-size: 13px;
    }


    /* -------------------------------------------------------
       RISK BADGES
    ------------------------------------------------------- */

    .high-risk {
        background-color: #ffe1e1;
        color: #c62828;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }


    .medium-risk {
        background-color: #fff1cc;
        color: #a66b00;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }


    .low-risk {
        background-color: #dff5e8;
        color: #16834f;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    try:
        return joblib.load(MODEL_PATH)

    except Exception as e:
        st.error(f"Unable to load model: {e}")
        return None


model = load_model()


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-title">
            📊 Telco AI
        </div>

        <div class="sidebar-subtitle">
            Customer Churn Prediction
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "👤 Customer Prediction",
            "📋 Prediction History"
        ]
    )

    st.divider()

    st.markdown(
        """
        ### 🚀 Features

        👤 Customer Analysis  
        📱 Service Analysis  
        💳 Billing Analysis  
        🎯 Churn Probability  
        📊 Prediction Charts  
        📋 Prediction History  
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption(
        "Machine Learning Prediction System"
    )


# ============================================================
# MODEL CHECK
# ============================================================

if model is None:

    st.error(
        "❌ Pickle model not found."
    )

    st.warning(
        "Please generate the model first."
    )

    st.code(
        "python train_model.py",
        language="powershell"
    )

    st.stop()


# ============================================================
# CUSTOMER PREDICTION
# ============================================================

if page == "👤 Customer Prediction":

    # --------------------------------------------------------
    # PAGE HEADER
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="title">
            📊 Telco Customer Churn Prediction
        </div>

        <div class="subtitle">
            AI-powered customer churn analysis and prediction system
        </div>
        """,
        unsafe_allow_html=True
    )


    # ========================================================
    # CUSTOMER INFORMATION
    # ========================================================

    st.markdown(
        """
        <div class="section-card">

        <h3>👤 Customer Information</h3>

        </div>
        """,
        unsafe_allow_html=True
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )


    with col2:

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x:
            "Yes" if x == 1 else "No"
        )


    with col3:

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )


    col1, col2, col3 = st.columns(3)


    with col1:

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )


    with col2:

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )


    with col3:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )


    # ========================================================
    # SERVICES
    # ========================================================

    st.markdown(
        """
        <div class="section-card">

        <h3>📱 Services</h3>

        </div>
        """,
        unsafe_allow_html=True
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        multiple_lines = st.selectbox(
            "Multiple Lines",
            [
                "Yes",
                "No",
                "No phone service"
            ]
        )


    with col2:

        internet_service = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )


    with col3:

        online_security = st.selectbox(
            "Online Security",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )


    col1, col2, col3 = st.columns(3)


    with col1:

        online_backup = st.selectbox(
            "Online Backup",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )


    with col2:

        device_protection = st.selectbox(
            "Device Protection",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )


    with col3:

        tech_support = st.selectbox(
            "Tech Support",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )


    col1, col2 = st.columns(2)


    with col1:

        streaming_tv = st.selectbox(
            "Streaming TV",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )


    with col2:

        streaming_movies = st.selectbox(
            "Streaming Movies",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )


    # ========================================================
    # BILLING INFORMATION
    # ========================================================

    st.markdown(
        """
        <div class="section-card">

        <h3>💳 Billing Information</h3>

        </div>
        """,
        unsafe_allow_html=True
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )


    with col2:

        paperless_billing = st.selectbox(
            "Paperless Billing",
            [
                "Yes",
                "No"
            ]
        )


    with col3:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )


    col1, col2 = st.columns(2)


    with col1:

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0
        )


    with col2:

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=1000.0,
            step=10.0
        )


    st.divider()


    # ========================================================
    # PREDICTION BUTTON
    # ========================================================

    predict_button = st.button(
        "🔮  Predict Customer Churn",
        use_container_width=True,
        type="primary"
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    if predict_button:

        # ----------------------------------------------------
        # INPUT DATA
        # ----------------------------------------------------

        input_data = pd.DataFrame({

            "gender": [gender],

            "SeniorCitizen": [
                senior_citizen
            ],

            "Partner": [
                partner
            ],

            "Dependents": [
                dependents
            ],

            "tenure": [
                tenure
            ],

            "PhoneService": [
                phone_service
            ],

            "MultipleLines": [
                multiple_lines
            ],

            "InternetService": [
                internet_service
            ],

            "OnlineSecurity": [
                online_security
            ],

            "OnlineBackup": [
                online_backup
            ],

            "DeviceProtection": [
                device_protection
            ],

            "TechSupport": [
                tech_support
            ],

            "StreamingTV": [
                streaming_tv
            ],

            "StreamingMovies": [
                streaming_movies
            ],

            "Contract": [
                contract
            ],

            "PaperlessBilling": [
                paperless_billing
            ],

            "PaymentMethod": [
                payment_method
            ],

            "MonthlyCharges": [
                monthly_charges
            ],

            "TotalCharges": [
                total_charges
            ]

        })


        try:

            # =================================================
            # MODEL PREDICTION
            # =================================================

            prediction = model.predict(
                input_data
            )

            result = prediction[0]


            # =================================================
            # CHURN PROBABILITY
            # =================================================

            churn_probability = None

            if hasattr(model, "predict_proba"):

                probability = model.predict_proba(
                    input_data
                )

                classes = list(
                    model.classes_
                )


                if 1 in classes:

                    churn_index = classes.index(1)

                    churn_probability = (
                        probability[0][churn_index]
                        * 100
                    )


                elif "Yes" in classes:

                    churn_index = classes.index("Yes")

                    churn_probability = (
                        probability[0][churn_index]
                        * 100
                    )


            # =================================================
            # DATE AND TIME
            # =================================================

            prediction_datetime = datetime.now()

            prediction_date = (
                prediction_datetime.strftime(
                    "%d-%m-%Y"
                )
            )

            prediction_time = (
                prediction_datetime.strftime(
                    "%I:%M:%S %p"
                )
            )


            # =================================================
            # RESULT
            # =================================================

            is_churn = str(result).lower() in [
                "1",
                "yes",
                "true",
                "churn"
            ]


            if is_churn:

                result_text = "CHURN"

            else:

                result_text = "NOT CHURN"


            # =================================================
            # RISK LEVEL
            # =================================================

            if churn_probability is not None:

                if churn_probability >= 70:

                    risk_level = "HIGH"

                elif churn_probability >= 40:

                    risk_level = "MEDIUM"

                else:

                    risk_level = "LOW"

            else:

                risk_level = "N/A"


            # =================================================
            # SAVE HISTORY
            # =================================================

            history_record = {

                "Date": prediction_date,

                "Time": prediction_time,

                "Result": result_text,

                "Churn Probability":
                    (
                        f"{churn_probability:.2f}%"
                        if churn_probability is not None
                        else "N/A"
                    ),

                "Risk Level": risk_level

            }


            st.session_state.prediction_history.append(
                history_record
            )


            # =================================================
            # RESULT HEADER
            # =================================================

            st.divider()

            st.markdown(
                """
                <div class="title">
                    📈 Prediction Result
                </div>
                """,
                unsafe_allow_html=True
            )


            # =================================================
            # RESULT STATUS CARD
            # =================================================

            if is_churn:

                st.markdown(
                    """
                    <div class="churn-result">

                    <h1>🔴 CUSTOMER LIKELY TO CHURN</h1>

                    <p>
                    The model predicts that this customer
                    has a higher possibility of leaving the service.
                    </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div class="no-churn-result">

                    <h1>🟢 CUSTOMER LIKELY TO STAY</h1>

                    <p>
                    The model predicts that this customer
                    is less likely to leave the service.
                    </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            # =================================================
            # RESULT METRICS
            # =================================================

            col1, col2, col3, col4 = st.columns(4)


            with col1:

                st.metric(
                    "🎯 Prediction",
                    result_text
                )


            with col2:

                if churn_probability is not None:

                    st.metric(
                        "📊 Churn Probability",
                        f"{churn_probability:.2f}%"
                    )

                else:

                    st.metric(
                        "📊 Churn Probability",
                        "N/A"
                    )


            with col3:

                st.metric(
                    "⚠️ Risk Level",
                    risk_level
                )


            with col4:

                st.metric(
                    "📅 Prediction Date",
                    prediction_date
                )


            # =================================================
            # DATE AND TIME
            # =================================================

            st.info(
                f"📅 **Prediction Date:** {prediction_date} "
                f"   |   "
                f"⏰ **Prediction Time:** {prediction_time}"
            )


            # =================================================
            # PROBABILITY SECTION
            # =================================================

            if churn_probability is not None:

                st.divider()

                st.subheader(
                    "🎯 Churn Probability Analysis"
                )


                # ---------------------------------------------
                # PROGRESS BAR
                # ---------------------------------------------

                st.write(
                    f"Customer Churn Probability: "
                    f"**{churn_probability:.2f}%**"
                )


                st.progress(
                    min(
                        int(churn_probability),
                        100
                    )
                )


                # ---------------------------------------------
                # RISK MESSAGE
                # ---------------------------------------------

                if risk_level == "HIGH":

                    st.error(
                        "🔴 HIGH RISK — Immediate customer "
                        "retention action may be required."
                    )

                elif risk_level == "MEDIUM":

                    st.warning(
                        "🟡 MEDIUM RISK — Customer should "
                        "be monitored."
                    )

                else:

                    st.success(
                        "🟢 LOW RISK — Customer is currently "
                        "less likely to churn."
                    )


                # =================================================
                # CHART DATA
                # =================================================

                no_churn_probability = (
                    100 - churn_probability
                )


                chart_data = pd.DataFrame({

                    "Prediction": [
                        "Churn",
                        "No Churn"
                    ],

                    "Probability": [
                        churn_probability,
                        no_churn_probability
                    ]

                })


                # =================================================
                # TWO CHARTS
                # =================================================

                chart_col1, chart_col2 = st.columns(2)


                # ---------------------------------------------
                # CHART 1
                # ---------------------------------------------

                with chart_col1:

                    st.markdown(
                        """
                        <div class="info-card">

                        <h3>📊 Prediction Probability</h3>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                    st.bar_chart(
                        chart_data.set_index(
                            "Prediction"
                        ),
                        height=300
                    )


                # ---------------------------------------------
                # CHART 2
                # ---------------------------------------------

                with chart_col2:

                    st.markdown(
                        """
                        <div class="info-card">

                        <h3>📈 Churn vs No Churn</h3>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                    comparison_data = pd.DataFrame({

                        "Probability (%)": [
                            churn_probability,
                            no_churn_probability
                        ]

                    }, index=[
                        "🔴 Churn",
                        "🟢 No Churn"
                    ])


                    st.bar_chart(
                        comparison_data,
                        height=300
                    )


            # =================================================
            # CUSTOMER SUMMARY
            # =================================================

            st.divider()

            st.subheader(
                "👤 Customer Summary"
            )


            summary_col1, summary_col2, summary_col3 = st.columns(3)


            with summary_col1:

                st.markdown(
                    f"""
                    <div class="info-card">

                    <b>👤 Gender</b><br>
                    {gender}

                    <br><br>

                    <b>👥 Partner</b><br>
                    {partner}

                    <br><br>

                    <b>👨‍👩‍👧 Dependents</b><br>
                    {dependents}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            with summary_col2:

                st.markdown(
                    f"""
                    <div class="info-card">

                    <b>📅 Tenure</b><br>
                    {tenure} Months

                    <br><br>

                    <b>🌐 Internet Service</b><br>
                    {internet_service}

                    <br><br>

                    <b>📄 Contract</b><br>
                    {contract}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            with summary_col3:

                st.markdown(
                    f"""
                    <div class="info-card">

                    <b>💰 Monthly Charges</b><br>
                    ₹ {monthly_charges:.2f}

                    <br><br>

                    <b>💳 Payment Method</b><br>
                    {payment_method}

                    <br><br>

                    <b>💵 Total Charges</b><br>
                    ₹ {total_charges:.2f}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            # =================================================
            # CUSTOMER INPUT
            # =================================================

            with st.expander(
                "👁️ View Complete Customer Input"
            ):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )


        except Exception as e:

            st.error(
                "❌ Prediction failed."
            )

            st.warning(
                "Please make sure the input columns "
                "match the columns used during training."
            )

            st.exception(e)


# ============================================================
# PREDICTION HISTORY
# ============================================================

elif page == "📋 Prediction History":

    st.markdown(
        """
        <div class="title">
            📋 Prediction History
        </div>

        <div class="subtitle">
            View previous customer churn predictions
        </div>
        """,
        unsafe_allow_html=True
    )


    st.divider()


    # ========================================================
    # NO HISTORY
    # ========================================================

    if len(st.session_state.prediction_history) == 0:

        st.info(
            "📭 No predictions available yet."
        )

        st.write(
            "Go to **Customer Prediction** "
            "and make your first prediction."
        )


    # ========================================================
    # HISTORY AVAILABLE
    # ========================================================

    else:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )


        # ----------------------------------------------------
        # HISTORY TABLE
        # ----------------------------------------------------

        st.subheader(
            "📋 Prediction Records"
        )


        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )


        st.divider()


        # ====================================================
        # HISTORY SUMMARY
        # ====================================================

        total_predictions = len(
            history_df
        )


        churn_count = len(
            history_df[
                history_df["Result"] == "CHURN"
            ]
        )


        not_churn_count = len(
            history_df[
                history_df["Result"] == "NOT CHURN"
            ]
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "🔮 Total Predictions",
                total_predictions
            )


        with col2:

            st.metric(
                "🔴 Churn",
                churn_count
            )


        with col3:

            st.metric(
                "🟢 Not Churn",
                not_churn_count
            )


        st.divider()


        # ====================================================
        # HISTORY CHART
        # ====================================================

        if total_predictions > 0:

            st.subheader(
                "📊 Prediction Summary"
            )


            summary_data = pd.DataFrame({

                "Count": [
                    churn_count,
                    not_churn_count
                ]

            }, index=[
                "🔴 Churn",
                "🟢 Not Churn"
            ])


            st.bar_chart(
                summary_data,
                height=300
            )


        st.divider()


        # ====================================================
        # CLEAR HISTORY
        # ====================================================

        if st.button(
            "🗑️ Clear Prediction History",
            use_container_width=True
        ):

            st.session_state.prediction_history = []

            st.success(
                "✅ Prediction history cleared successfully."
            )

            st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">

    📊 <b>Telco Customer Churn Prediction System</b>
    <br><br>

    Machine Learning • Python • Scikit-learn • Streamlit

    </div>
    """,
    unsafe_allow_html=True
)