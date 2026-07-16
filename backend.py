import numpy as np
import pandas as pd
import pickle
# pyrefly: ignore [missing-import]
from surprise import KNNBasic, Reader, Dataset, NMF as SurpriseNMF
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow import keras

# Configure TensorFlow to use GPU if available, otherwise fallback to CPU
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    try:
        # Enable memory growth to avoid allocating all GPU memory at once
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print(f"TensorFlow is using GPU: {physical_devices}")
    except RuntimeError as e:
        print(f"Error configuring GPU memory growth: {e}")
else:
    print("No GPU detected by TensorFlow. Falling back to CPU.")


# Added load_model function
def save_model(model, filename):
    import os
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'wb') as f:
        pickle.dump(model, f)


def load_model(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)



models = ("Course Similarity",
          "User Profile",
          "Clustering",
          "Clustering with PCA",
          "KNN",
          "NMF",
          "Neural Network",
          "Regression with Embedding Features",
          "Classification with Embedding Features")


def load_ratings():
    return pd.read_csv("data/ratings.csv")


def load_course_sims():
    return pd.read_csv("data/sim.csv")


def load_courses():
    df = pd.read_csv("data/course_processed.csv")
    df['TITLE'] = df['TITLE'].str.title()
    return df


def load_bow():
    return pd.read_csv("data/courses_bows.csv")


def add_new_ratings(new_courses):
    res_dict = {}
    if len(new_courses) > 0:
        # Create a new user id, max id + 1
        ratings_df = load_ratings()
        new_id = ratings_df['user'].max() + 1
        users = [new_id] * len(new_courses)
        ratings = [3.0] * len(new_courses)
        res_dict['user'] = users
        res_dict['item'] = new_courses
        res_dict['rating'] = ratings
        new_df = pd.DataFrame(res_dict)
        updated_ratings = pd.concat([ratings_df, new_df])
        updated_ratings.to_csv("data/ratings.csv", index=False)
        return new_id


# Helper function for user courses
def _get_user_courses(user_id):
    ratings_df = load_ratings()
    user_ratings = ratings_df[ratings_df['user'] == user_id]
    enrolled_course_ids = user_ratings['item'].to_list()
    all_course_ids = set(ratings_df['item'].unique())
    unrated_courses = all_course_ids.difference(enrolled_course_ids)
    return enrolled_course_ids, unrated_courses

# Create course id to index and index to id mappings
def get_doc_dicts():
    bow_df = load_bow()
    grouped_df = bow_df.groupby(['doc_index', 'doc_id']).max().reset_index(drop=False)
    idx_id_dict = grouped_df[['doc_id']].to_dict()['doc_id']
    id_idx_dict = {v: k for k, v in idx_id_dict.items()}
    del grouped_df
    return idx_id_dict, id_idx_dict


def course_similarity_recommendations(idx_id_dict, id_idx_dict, enrolled_course_ids, sim_matrix):
    all_courses = set(idx_id_dict.values())
    unselected_course_ids = all_courses.difference(enrolled_course_ids)
    # Create a dictionary to store your recommendation results
    res = {}
    # First find all enrolled courses for user
    for enrolled_course in enrolled_course_ids:
        for unselect_course in unselected_course_ids:
            if enrolled_course in id_idx_dict and unselect_course in id_idx_dict:
                idx1 = id_idx_dict[enrolled_course]
                idx2 = id_idx_dict[unselect_course]
                sim = sim_matrix[idx1][idx2]
                if unselect_course not in res:
                    res[unselect_course] = sim
                else:
                    if sim >= res[unselect_course]:
                        res[unselect_course] = sim
    res = {k: v for k, v in sorted(res.items(), key=lambda item: item[1], reverse=True)}
    return res


# Model training
def train(model_name, params):
    try:
        if model_name == models[0]:
            pass
        elif model_name == models[1]:
            pass
        elif model_name == models[2]:
            bow_df = load_bow()
            pivot_df = bow_df.pivot(index='doc_id', columns='token', values='bow').fillna(0)
            kmeans = KMeans(n_clusters=params.get("cluster_no", 20), n_init=10)
            kmeans.fit(pivot_df)
            save_model(kmeans, "./models/kmeans_model.pkl")
        elif model_name == models[3]:
            bow_df = load_bow()
            pivot_df = bow_df.pivot(index='doc_id', columns='token', values='bow').fillna(0)
            pca = PCA(n_components=params.get("pca_components", 10))
            reduced = pca.fit_transform(pivot_df)
            kmeans = KMeans(n_clusters=params.get("cluster_no", 20), n_init=10)
            kmeans.fit(reduced)
            save_model(pca, "./models/pca_model.pkl")
            save_model(kmeans, "./models/kmeans_pca_model.pkl")
        elif model_name == models[4]:
            knn_model = KNNBasic(k=params.get("k", 3), min_k=params.get("min_k", 1), sim_options=params.get("sim_options", {'name':'cosine'}))
            reader = Reader(rating_scale=(2, 3))
            dataset = Dataset.load_from_df(load_ratings()[['user', 'item', 'rating']], reader)
            trainset = dataset.build_full_trainset()
            knn_model.fit(trainset)
            save_model(knn_model, "./models/knn_model.pkl")
        elif model_name == models[5]:
            nmf_model = SurpriseNMF(n_factors=params.get("n_factors", 15), n_epochs=params.get("n_epochs", 50))
            reader = Reader(rating_scale=(2, 3))
            dataset = Dataset.load_from_df(load_ratings()[['user', 'item', 'rating']], reader)
            trainset = dataset.build_full_trainset()
            nmf_model.fit(trainset)
            save_model(nmf_model, "./models/nmf_model.pkl")
        elif model_name in [models[6], models[7], models[8]]:
            ratings = load_ratings()
            user_ids = ratings['user'].unique()
            item_ids = ratings['item'].unique()
            user2idx = {o:i for i,o in enumerate(user_ids)}
            item2idx = {o:i for i,o in enumerate(item_ids)}
            ratings['user_idx'] = ratings['user'].map(user2idx)
            ratings['item_idx'] = ratings['item'].map(item2idx)
            n_users = len(user_ids)
            n_items = len(item_ids)
            user_in = keras.layers.Input(shape=(1,))
            item_in = keras.layers.Input(shape=(1,))
            emb_size = params.get('embedding_size', 15)
            u_emb = keras.layers.Embedding(n_users, emb_size)(user_in)
            i_emb = keras.layers.Embedding(n_items, emb_size)(item_in)
            if model_name == models[6]:  # Neural Network
                x = keras.layers.Concatenate()([u_emb, i_emb])
                x = keras.layers.Flatten()(x)
                x = keras.layers.Dense(32, activation='relu')(x)
                x = keras.layers.Dense(1)(x)
            elif model_name == models[7]:  # Regression
                x = keras.layers.Dot(axes=2)([u_emb, i_emb])
                x = keras.layers.Flatten()(x)
            elif model_name == models[8]:  # Classification
                x = keras.layers.Concatenate()([u_emb, i_emb])
                x = keras.layers.Flatten()(x)
                x = keras.layers.Dense(1, activation='sigmoid')(x)
            model = keras.Model([user_in, item_in], x)
            loss = 'binary_crossentropy' if model_name == models[8] else 'mse'
            model.compile(optimizer='adam', loss=loss)
            target = (ratings['rating'] > 2.5).astype(int) if model_name == models[8] else ratings['rating']
            model.fit([ratings['user_idx'], ratings['item_idx']], target, epochs=params.get('epochs', 5), verbose=0)
            model.save(f"./models/{model_name.replace(' ', '_').lower()}.keras")
            save_model((user2idx, item2idx), f"./models/{model_name.replace(' ', '_').lower()}_mapping.pkl")
    except Exception as e:
        raise Exception(f"Training failed for {model_name}: {str(e)}")


def predict(model_name, user_ids, params):
    try:
        # Default sim_threshold handling (for % vs float values)
        raw_sim_threshold = params.get("sim_threshold", 60)
        sim_threshold = raw_sim_threshold / 100.0 if raw_sim_threshold > 3 else raw_sim_threshold
        top_courses = params.get("top_courses", 10)
        
        idx_id_dict, id_idx_dict = get_doc_dicts()
        sim_matrix = load_course_sims().to_numpy()
        users = []
        courses = []
        scores = []
        res_dict = {}

        for user_id in user_ids:
            enrolled_course_ids, unrated_courses = _get_user_courses(user_id)
            user_predictions = []

            if model_name == models[0]:
                res = course_similarity_recommendations(idx_id_dict, id_idx_dict, enrolled_course_ids, sim_matrix)
                for key, score in res.items():
                    if score >= sim_threshold:
                        user_predictions.append((key, score))

            elif model_name == models[1]:
                bow_df = load_bow()
                pivot_df = bow_df.pivot(index='doc_id', columns='token', values='bow').fillna(0)
                enrolled_vectors = pivot_df[pivot_df.index.isin(enrolled_course_ids)]
                if len(enrolled_vectors) > 0:
                    user_vector = enrolled_vectors.mean(axis=0).values.reshape(1, -1)
                    unrated_vectors = pivot_df[pivot_df.index.isin(unrated_courses)]
                    from sklearn.metrics.pairwise import cosine_similarity
                    sims = cosine_similarity(user_vector, unrated_vectors.values)[0]
                    for course_id, score in zip(unrated_vectors.index, sims):
                        if score >= sim_threshold:
                            user_predictions.append((course_id, score))

            elif model_name in [models[2], models[3]]:
                model_path = "./models/kmeans_model.pkl" if model_name == models[2] else "./models/kmeans_pca_model.pkl"
                kmeans = load_model(model_path)
                bow_df = load_bow()
                pivot_df = bow_df.pivot(index='doc_id', columns='token', values='bow').fillna(0)
                features = pivot_df
                if model_name == models[3]:
                    pca = load_model("./models/pca_model.pkl")
                    features = pd.DataFrame(pca.transform(pivot_df), index=pivot_df.index)
                
                enrolled_features = features[features.index.isin(enrolled_course_ids)]
                if len(enrolled_features) > 0:
                    enrolled_clusters = kmeans.predict(enrolled_features)
                    unrated_features = features[features.index.isin(unrated_courses)]
                    unrated_clusters = kmeans.predict(unrated_features)
                    distances = kmeans.transform(unrated_features)
                    for i, course_id in enumerate(unrated_features.index):
                        cluster_idx = unrated_clusters[i]
                        if cluster_idx in enrolled_clusters:
                            score = 1.0 / (1.0 + distances[i][cluster_idx])
                            if score >= sim_threshold:
                                user_predictions.append((course_id, score))

            elif model_name in [models[4], models[5]]:
                model_path = "./models/knn_model.pkl" if model_name == models[4] else "./models/nmf_model.pkl"
                model = load_model(model_path)
                for course_id in unrated_courses:
                    prediction = model.predict(user_id, course_id)
                    if prediction.est >= sim_threshold:
                        user_predictions.append((course_id, prediction.est))

            elif model_name in [models[6], models[7], models[8]]:
                model_path = f"./models/{model_name.replace(' ', '_').lower()}.keras"
                mapping_path = f"./models/{model_name.replace(' ', '_').lower()}_mapping.pkl"
                model = keras.models.load_model(model_path)
                user2idx, item2idx = load_model(mapping_path)
                if user_id in user2idx:
                    u_idx = user2idx[user_id]
                    valid_unrated = [c for c in unrated_courses if c in item2idx]
                    if valid_unrated:
                        i_indices = [item2idx[c] for c in valid_unrated]
                        u_indices = [u_idx] * len(i_indices)
                        predictions = model.predict([np.array(u_indices), np.array(i_indices)], verbose=0)
                        for course_id, pred in zip(valid_unrated, predictions):
                            score = float(pred[0])
                            if score >= sim_threshold:
                                user_predictions.append((course_id, score))

            user_predictions.sort(key=lambda x: x[1], reverse=True)
            for course_id, score in user_predictions[:top_courses]:
                users.append(user_id)
                courses.append(course_id)
                scores.append(score)

        res_dict['USER'] = users
        res_dict['COURSE_ID'] = courses
        res_dict['SCORE'] = scores
        res_df = pd.DataFrame(res_dict, columns=['USER', 'COURSE_ID', 'SCORE'])
        return res_df
    except Exception as e:
        raise Exception(f"Prediction failed for {model_name}: {str(e)}")
