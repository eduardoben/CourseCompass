from altair import value
import streamlit as st
import pandas as pd
import time
import backend as backend

from st_aggrid import AgGrid
from st_aggrid.grid_options_builder import GridOptionsBuilder
from st_aggrid import GridUpdateMode, DataReturnMode
# Basic webpage setup
import streamlit as st
import pandas as pd
import time
import backend as backend

from st_aggrid import AgGrid
from st_aggrid.grid_options_builder import GridOptionsBuilder
from st_aggrid import GridUpdateMode, DataReturnMode

# Basic webpage setup
st.set_page_config(
   page_title="CourseCompass",
   layout="wide",
   initial_sidebar_state="expanded",
)

# ------- Functions ------
@st.cache_data
def load_ratings():
    return backend.load_ratings()

@st.cache_data
def load_course_sims():
    return backend.load_course_sims()

@st.cache_data
def load_courses():
    return backend.load_courses()

@st.cache_data
def load_bow():
    return backend.load_bow()

def init__recommender_app():
    with st.spinner('Loading knowledge base...'):
        course_df = load_courses()

    st.markdown("""
        <div style='text-align: center; padding-bottom: 2rem;'>
            <h1 style='font-family: sans-serif; letter-spacing: 2px;'>CourseCompass</h1>
            <p style='color: gray; font-size: 1.2rem;'>Navigate your learning journey with AI-powered recommendations</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.info("Step 1: Select the courses you have already audited or completed to build your profile.")
    
    # Build an interactive table for `course_df`
    gb = GridOptionsBuilder.from_dataframe(course_df)
    gb.configure_default_column(enablePivot=True, enableValue=True, enableRowGroup=True)
    gb.configure_selection(selection_mode="multiple", use_checkbox=True)
    gb.configure_side_bar()
    grid_options = gb.build()

    # Create a grid response
    response = AgGrid(
        course_df,
        gridOptions=grid_options,
        enable_enterprise_modules=True,
        update_mode=GridUpdateMode.MODEL_CHANGED,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        fit_columns_on_grid_load=False,
    )

    results = pd.DataFrame(response["selected_rows"], columns=['COURSE_ID', 'TITLE', 'DESCRIPTION'])
    if not results.empty:
        results = results[['COURSE_ID', 'TITLE']]
        st.success(f"{len(results)} courses added to your profile.")
    else:
        st.warning("Please select at least one course to receive personalized recommendations.")
        
    return results

def train(model_name, params):
    try:
        with st.spinner(f'Training {model_name}... This may take a moment.'):
            start_time = time.time()
            backend.train(model_name, params)
            elapsed = time.time() - start_time
        st.success(f'Model trained successfully in {elapsed:.2f} seconds!')
    except Exception as e:
        st.error(f"Error during training: {str(e)}")

def predict(model_name, user_ids, params):
    res = None
    try:
        with st.spinner('Analyzing your profile and generating course recommendations...'):
            res = backend.predict(model_name, user_ids, params)
        st.success('Recommendations generated successfully!')
        return res
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        return None

# ------ UI ------
# Sidebar
st.sidebar.markdown("## Configuration")

selected_courses_df = init__recommender_app()

st.sidebar.markdown("### 1. Recommendation Model")
model_selection = st.sidebar.selectbox(
    "Choose algorithm:",
    backend.models
)

# Model descriptions
model_desc = {
    backend.models[0]: "Recommends courses similar to your selections based on predefined similarity scores.",
    backend.models[1]: "Builds a feature profile from your selections and compares it to unrated courses.",
    backend.models[2]: "Groups courses into clusters and recommends items from your favorite clusters.",
    backend.models[3]: "Applies dimensionality reduction before clustering for noise reduction.",
    backend.models[4]: "Uses K-Nearest Neighbors to find similar items based on rating history.",
    backend.models[5]: "Uses Matrix Factorization to discover latent features in rating patterns.",
    backend.models[6]: "Deep learning model that learns complex non-linear interactions.",
    backend.models[7]: "Predicts continuous rating scores using neural embeddings.",
    backend.models[8]: "Predicts the probability of you liking a course using neural embeddings."
}
st.sidebar.info(model_desc.get(model_selection, ""))

params = {}
with st.sidebar.expander("Hyper-parameters", expanded=True):
    # Output controls
    top_courses = st.selectbox("Number of recommendations", [5, 10, 20], index=1)
    params['top_courses'] = top_courses
    
    # Model specific controls
    if model_selection == backend.models[0]:
        course_sim_threshold = st.slider('Similarity Threshold %', min_value=0, max_value=100, value=50, step=10)
        params['sim_threshold'] = course_sim_threshold
    
    elif model_selection == backend.models[1]:
        profile_sim_threshold = st.slider('Profile Similarity Threshold %', min_value=0, max_value=100, value=50, step=10)
        params['sim_threshold'] = profile_sim_threshold 
        
    elif model_selection == backend.models[2]:
        params["cluster_no"] = st.slider('Number of Clusters', min_value=2, max_value=50, value=20, step=1)
        params['sim_threshold'] = st.slider('Similarity Threshold %', min_value=0, max_value=100, value=50, step=10)
        
    elif model_selection == backend.models[3]:
        params["cluster_no"] = st.slider('Number of Clusters', min_value=2, max_value=50, value=20, step=1)
        params["pca_components"] = st.slider('PCA Components', min_value=2, max_value=20, value=10, step=1)
        params['sim_threshold'] = st.slider('Similarity Threshold %', min_value=0, max_value=100, value=50, step=10)
        
    elif model_selection == backend.models[4]:
        params["k"] = st.slider('K-Nearest Neighbors', min_value=1, max_value=20, value=3)
        user_based = st.checkbox("User Based", value=False)
        params["sim_options"] = {"name": st.selectbox("Similarity Method", ['cosine', 'msd', 'pearson', 'pearson_baseline']), "user_based": user_based}
        params["min_k"] = st.slider('Minimum K', min_value=1, max_value=10, value=1)
        params["sim_threshold"] = st.slider('Minimum Score Threshold', min_value=0.0, max_value=3.0, value=2.0, step=0.1)
        
    elif model_selection == backend.models[5]:
        params["n_factors"] = st.slider('Number of Factors', min_value=5, max_value=50, value=15, step=1)
        params["n_epochs"] = st.slider('Number of Epochs', min_value=10, max_value=100, value=50, step=10)
        params["sim_threshold"] = st.slider('Minimum Score Threshold', min_value=0.0, max_value=3.0, value=2.0, step=0.1)
        
    elif model_selection in [backend.models[6], backend.models[7], backend.models[8]]:
        params["embedding_size"] = st.slider('Embedding Size', min_value=5, max_value=50, value=15, step=1)
        params["epochs"] = st.slider('Epochs', min_value=1, max_value=20, value=5, step=1)
        params["sim_threshold"] = st.slider('Minimum Score Threshold', min_value=0.0, max_value=3.0, value=2.0, step=0.1) if model_selection != backend.models[8] else st.slider('Minimum Probability', min_value=0.0, max_value=1.0, value=0.5, step=0.1)

st.sidebar.markdown("### 2. Training")
if st.sidebar.button("Train Model", use_container_width=True):
    train(model_selection, params)

st.sidebar.markdown("### 3. Prediction")
if st.sidebar.button("Recommend New Courses", type="primary", use_container_width=True):
    if selected_courses_df.shape[0] > 0:
        new_id = backend.add_new_ratings(selected_courses_df['COURSE_ID'].values)
        res_df = predict(model_selection, [new_id], params)
        
        if res_df is not None and not res_df.empty:
            res_df = res_df[['COURSE_ID', 'SCORE']]
            course_df = load_courses()
            res_df = pd.merge(res_df, course_df, on=["COURSE_ID"]).drop('COURSE_ID', axis=1)
            
            st.markdown("### Recommended for You")
            # Present results in a sortable AgGrid instead of a static table
            gb_res = GridOptionsBuilder.from_dataframe(res_df)
            gb_res.configure_default_column(sortable=True, filter=True)
            gb_res.configure_column("SCORE", type=["numericColumn", "numberColumnFilter", "customNumericFormat"], precision=3)
            grid_res_options = gb_res.build()
            
            AgGrid(
                res_df,
                gridOptions=grid_res_options,
                enable_enterprise_modules=False,
                fit_columns_on_grid_load=True,
                theme="streamlit"
            )
        else:
            st.info("No recommendations found matching your criteria. Try lowering the similarity threshold or selecting more courses.")
    else:
        st.error("You must select at least one course before getting recommendations.")
