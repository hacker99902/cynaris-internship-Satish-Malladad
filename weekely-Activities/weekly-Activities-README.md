# Weekly Activities — AI/ML Internship

This document summarizes the weekly learning activities, practical exercises, and deliverables completed as part of the AI/ML internship. The activities are organized by week and day.

> **Project context:** The practical exercises use the **AI Capstone — Local AI Assistant with Ollama** as the project dataset/application context where specified. This file documents the weekly learning activities; the Capstone application's architecture and implementation are documented separately in `projects/AI-Capstone-Local-Assistant/README.md`.

---

## Week 1 — Foundation

**Completion shown in internship portal:** 5/5 lessons

### Day 1 — Python for ML: NumPy Fundamentals

**Focus:** Clone and run the project locally, verify the environment, and get familiar with the Python setup used for machine-learning work.

**Activities**
- Clone the internship repository.
- Create and activate a Python virtual environment.
- Install the required project dependencies.
- Install and run the local Ollama model (`llama3.2:3b`).
- Run the application and verify that it responds.
- Capture evidence of the running application.
- Create a Git repository commit documenting the setup.

**Deliverable shown in the portal:** Screenshot of the running application and a Git commit containing setup notes in the README.

### Day 2 — Pandas for Data Manipulation

**Focus:** Explore the codebase and understand its organization.

**Activities**
- List the top-level directories in the project.
- Identify the main entry-point file.
- Identify important Python modules and describe their responsibilities.
- Locate configuration and environment-related files.
- Document the project folder structure with a short description of each folder.

**Deliverable shown in the portal:** README documentation describing the project folder structure.

### Day 3 — Data Loading, Cleaning and Inspection

**Focus:** Understand how data enters the application, how it is processed, and what output it produces.

**Activities**
- Identify the input data or input source accepted by the project.
- Trace the data-processing flow through the relevant code.
- Identify the output produced by the project.
- Draw a simple data-flow diagram using ASCII.
- Document local LLM inference with Ollama, system prompts, and conversational context.

**Deliverable shown in the portal:** README update containing an ASCII data-flow diagram.

### Day 4 — Exploratory Data Analysis (EDA)

**Focus:** Load a sample dataset into the project and inspect its basic properties.

**Activities**
- Obtain a sample dataset, including a custom system prompt and a set of 10 test questions for the assistant.
- Load the dataset using Pandas or the project's native data-loading method.
- Print the number of rows, columns, and data types.
- Display a five-row preview.
- Log or display the dataset in the project's UI or terminal.
- Commit the sample dataset to the repository.

**Deliverable shown in the portal:** Screenshot showing the data loaded in the project and a committed sample dataset (for example, `data/sample_dataset.csv`).

### Day 5 — Data Visualisation: Matplotlib and Seaborn

**Focus:** Produce and capture a visible result from the project using the loaded dataset.

**Activities**
- Run the project using the loaded dataset.
- Capture the local assistant responding correctly to at least three test questions through the CLI.
- Save the output as an image or text/CSV evidence file.
- Add a short README section describing the data used and the output obtained.
- Commit the script, data, and output file.
- Review the result and identify any surprises to discuss with the mentor.

**Deliverable shown in the portal:** A project output (the portal screenshot displays a generated function/output value).

---

## Week 2 — Feature Engineering

**Completion shown in internship portal:** 5/5 lessons

### Day 1 — Feature Engineering and Encoding

**Task:** Run EDA on the project dataset.

**Focus:** Explore the loaded project dataset to understand distributions, outliers, and patterns before further processing.

**Activities**
- Load the sample dataset and run `df.describe()`; note unexpected minimum and maximum values.
- Plot the distribution of the target variable using a histogram or `value_counts()`.
- Find the three strongest correlations between features.
- Identify columns with more than 5% missing values.
- Write a five-bullet EDA summary at the top of the notebook.

**Deliverable specified in the portal:** `notebooks/week2_day1_eda.ipynb` containing EDA on the project dataset.

### Day 2 — Feature Scaling and Selection

**Task:** Handle missing data.

**Focus:** Identify, document, and handle missing values using a strategy appropriate to each column's data type.

**Activities**
- Find columns containing missing values using `df.isnull().sum()`.
- Impute numeric columns using the median rather than the mean, to reduce sensitivity to outliers.
- Impute categorical columns using the mode or an `"Unknown"` category.
- Consider dropping columns with more than 40% missing values.
- Verify that no missing values remain using `assert df.isnull().sum().sum() == 0`.

**Deliverable specified in the portal:** `data/cleaned_dataset.csv`, with zero missing values verified.

### Day 3 — Handling Imbalanced Data: SMOTE

**Task:** Feature engineering.

**Focus:** Create at least two useful features from existing columns and assess whether they add meaningful information.

**Activities**
- Review numeric columns for useful ratios, differences, or logarithmic transformations.
- Review date/time columns for extractable values such as year, month, and day of week.
- Create `feature_1` as a ratio, interaction, or derived field, and document why it may help.
- Create `feature_2` as a text length, count, or binned numerical field.
- Rerun EDA on the engineered features to check whether they add useful signal.

**Deliverable specified in the portal:** `notebooks/feature_engineering.ipynb` with at least two new features explained.

### Day 4 — Train/Test Split and Cross-Validation

**Task:** Normalise and scale.

**Focus:** Apply suitable scaling to numeric features and document the scaler choice.

**Activities**
- Identify features that need scaling because of different units, ranges, or variances.
- Apply `StandardScaler` to features intended for gradient-based models.
- Apply `MinMaxScaler` when bounded inputs in the range `[0, 1]` are required.
- Compare feature distributions before and after scaling using side-by-side histograms.
- Save the fitted scaler as `models/scaler.pkl` for reuse in the serving pipeline.

**Deliverable specified in the portal:** `notebooks/scaling.ipynb` with before/after comparisons and `models/scaler.pkl`.

### Day 5 — Week 2 Project: End-to-End Preprocessing Pipeline

**Task:** Combine preprocessing operations into one callable pipeline.

**Focus:** Create a reusable function that applies the data-preparation steps consistently.

**Activities**
- Create `preprocessing/pipeline.py` with a `preprocess(df)` function.
- Make the function load/process the CSV, handle missing values, engineer features, scale the data, and return `X, y`.
- Add a `__main__` block so running the file processes `data/cleaned_dataset.csv` end to end.
- Write a three-line docstring describing the function.
- Run `python preprocessing/pipeline.py` and verify that it completes without errors.

**Deliverable specified in the portal:** `preprocessing/pipeline.py` containing a documented, callable preprocessing function that runs without errors.

---

## Week 3 — ML Models

**Completion shown in internship portal:** 5/5 lessons

### Day 1 — Linear Regression: Scikit-Learn

**Task:** Add a baseline model.

**Focus:** Train a simple baseline model on the processed dataset to establish a reference score before trying more complex approaches.

**Activities**
- Run `preprocessing/pipeline.py` to confirm the data is ready.
- Train a `LogisticRegression` or `LinearRegression` baseline using Scikit-learn.
- Print the model's accuracy or RMSE, along with a five-row sample comparing predictions with actual values.
- Save predictions to `models/linear_predictions.csv`.
- Save the baseline score to `models/results.csv` with the model name, metric name, score, and date.

**Deliverable specified in the portal:** `models/linear_predictions.csv` and `models/results.csv` containing baseline scores.

### Day 2 — Logistic Regression and Classification

**Task:** Add classification/scoring.

**Focus:** Improve on the baseline using a tree-based classifier or ranker and compare its score with the baseline.

**Activities**
- Train a `RandomForestClassifier` or `GradientBoostingClassifier` on the dataset.
- Compare its score against the baseline recorded in `models/results.csv`.
- Identify the five most important features using `model.feature_importances_`.
- Save predictions to `data/scored_records.csv`.
- Append the new model's score as a row in `models/results.csv`.

**Deliverable specified in the portal:** `data/scored_records.csv` and an updated `models/results.csv`.

### Day 3 — Decision Trees and Random Forests

**Task:** Add decision-tree rules.

**Focus:** Train a shallow decision tree and extract human-readable rules to make model decisions easier to interpret.

**Activities**
- Train a `DecisionTreeClassifier` with `max_depth=5`.
- Export the decision rules to text using `sklearn.tree.export_text()`.
- Save the rules to `models/decision_tree_rules.txt`.
- Plot and save feature importances as `models/feature_importances.png`.
- Append the decision-tree score to `models/results.csv`.

**Deliverable specified in the portal:** `models/decision_tree_rules.txt` and `models/feature_importances.png`.

### Day 4 — SVM and KNN: When to Use What

**Task:** Train the best model.

**Focus:** Compare the evaluated models and train a final optimised version of the best-performing model.

**Activities**
- Read `models/results.csv` and identify the best model using the selected metric.
- Retrain that model on the full training set, rather than only the train/test split.
- Save the model as `models/best_model.pkl` using `joblib`.
- Create `models/model_card.md` documenting the model name, training data, metric, and known limitations.
- Commit both files for mentor review before Week 4.

**Deliverable specified in the portal:** `models/best_model.pkl` and `models/model_card.md`.

### Day 5 — Hyperparameter Tuning: GridSearch and RandomSearch

**Task:** Design an enhancement plan.

**Focus:** Plan a specific improvement to the assistant before starting Week 4.

**Activities**
- Define the enhancement: add a vector memory store so the assistant can remember facts from previous sessions.
- Write `docs/enhancement_plan.md` with the goal, technique, expected metric improvement, and files to change.
- List any new libraries or data sources required.
- Estimate the work by dividing the enhancement into three subtasks, each taking less than two hours.
- Obtain mentor approval of `docs/enhancement_plan.md` before starting Week 4.

**Deliverable specified in the portal:** `docs/enhancement_plan.md`, approved by the mentor before Week 4.


---

## Week 4 — Evaluation

**Completion shown in internship portal:** 6/6 lessons

### Day 1 — Model Evaluation Metrics: Precision, Recall, AUC

**Task:** Cross-validation and evaluation.

**Focus:** Use k-fold cross-validation to obtain a more reliable estimate of model generalisation performance than a single train/test split.

**Activities**
- Run 5-fold cross-validation on the best model saved as `models/best_model.pkl`.
- Print the mean and standard deviation of accuracy or RMSE across folds.
- Plot a learning curve showing training score versus validation score across training-set sizes.
- Save the learning curve as `models/learning_curve.png`.
- Append cross-validation scores to `models/results.csv`.

**Deliverable specified in the portal:** `models/results.csv` containing cross-validation scores and `models/learning_curve.png`.

### Day 2 — Bias-Variance Tradeoff and Regularisation

**Task:** Hyperparameter tuning.

**Focus:** Systematically search for better model settings and document the improvement over the baseline.

**Activities**
- Define a parameter grid for the best model, using 3–5 parameters with 2–3 values each.
- Run `RandomizedSearchCV` with `n_iter=20` and `cv=5` on the training set.
- Print the best parameters and best cross-validation score.
- Retrain the model on the full training data using the best parameters and save it as `models/tuned_model.pkl`.
- Update `models/model_card.md` with the tuned parameters and improved score.

**Deliverable specified in the portal:** `models/tuned_model.pkl` and an updated `models/model_card.md` showing the improvement.

### Day 3 — Model Serialisation: Joblib and Pickle

**Task:** Choose the right metrics.

**Focus:** Select and compute evaluation metrics that are appropriate for the problem rather than relying on accuracy alone.

**Activities**
- Identify whether the problem requires precision/recall, F1, AUC-ROC, or regression metrics such as RMSE/MAE.
- Compute the relevant metrics using the tuned model's test-set predictions.
- Build a confusion matrix and plot it as a heatmap.
- Write `docs/model_performance.md` containing a table of metrics and their interpretation.
- Clearly state which metric is being optimised and why.

**Deliverable specified in the portal:** `docs/model_performance.md` with a metrics table and interpretation.

### Day 4 — FastAPI Model Serving Endpoint

**Task:** Implement the enhancement (Day 1).

**Focus:** Begin the enhancement planned in Week 3 by adding a vector memory store so the assistant can remember facts from previous sessions.

**Activities**
- Implement the first sub-task from the enhancement plan: add a vector memory store.
- Create a new enhancement branch (the portal shows `b-feature/enhancement`).
- Write skeleton code with clear TODO comments for the remaining sub-tasks.
- Verify that the main project still runs without errors after the changes.
- Commit the enhancement skeleton with a descriptive commit message.

**Deliverable specified in the portal:** GitHub commit containing the enhancement skeleton, with the project still running without errors.

### Day 5 — Week 4 Project: Package and Serve Your Model

**Task:** Package and serve the model.

**Focus:** Build a production-ready serving layer so a model can be queried through an HTTP API.

**Activities**
- Create `app.py` with a FastAPI application exposing a `/predict` endpoint.
- Configure the endpoint to accept a JSON request containing the required input data.
- Add a `/health` endpoint returning a status and model information.
- Test the service by running `uvicorn app:app --reload` and calling the prediction endpoint.
- Commit `app.py` and `requirements.txt`.

**Deliverable specified in the portal:** `app.py` and `requirements.txt`, with the prediction and health endpoints tested.


---

## Week 5 — Local AI Assistant with Ollama and ChromaDB

**Project:** AI Capstone — Local AI Assistant with Ollama  
**Focus:** Run a local language model, apply prompt engineering, and build semantic document retrieval and PDF question answering with ChromaDB.

### Day 1 — Running LLMs Locally with Ollama

**Focus:** Set up Ollama and run a local language model from Python.

**Activities**
- Install and configure Ollama.
- Pull and run the `llama3.2:3b` model.
- Connect the local model to Python using LangChain.
- Configure a custom system prompt.
- Build an interactive command-line assistant that accepts user questions.
- Maintain conversation history during the session.
- Test the assistant and capture execution evidence.

**Deliverables**
- `W5D1_Ollama/main.py`
- `W5D1_Ollama/requirements.txt`
- README setup instructions and execution evidence.

### Day 2 — Prompt Engineering and System Prompts with Ollama

**Focus:** Control the assistant's behavior through a system prompt and test conversational responses.

**Activities**
- Configure a custom system prompt for the local assistant.
- Use `llama3.2:3b` through Ollama.
- Build an interactive conversation loop.
- Test the assistant with different questions and prompts.
- Record prompt-engineering observations.
- Capture execution evidence.

**Deliverables**
- `W5D2_Prompt_Engineering_Ollama/main.py`
- `W5D2_Prompt_Engineering_Ollama/requirements.txt`
- `prompt_comparison_notes.md`
- README documentation and execution evidence.

### Day 3 — ChromaDB Vector Store Setup and Embedding Documents

**Focus:** Store document embeddings and retrieve relevant information using vector similarity search.

**Activities**
- Install and configure ChromaDB.
- Create a vector collection.
- Add 20 sample documents with embeddings.
- Perform similarity search and inspect the retrieved results.
- Apply metadata filtering and verify the results.
- Load and split PDF content into chunks.
- Store PDF embeddings in ChromaDB.
- Retrieve the top three relevant chunks and pass the context to Ollama for question answering.

**Deliverables**
- `W5D3_ChromaDB/main.py`
- `W5D3_ChromaDB/requirements.txt`
- Sample PDF in `documents/`
- README documentation and execution evidence.

### Day 4 — Semantic Search with ChromaDB

**Focus:** Implement semantic search over embedded documents and use retrieved PDF context to answer questions.

**Activities**
- Create a ChromaDB collection and add 20 sample documents with embeddings.
- Configure cosine similarity for vector search.
- Retrieve the most relevant documents for a natural-language query.
- Filter search results using document metadata.
- Read a PDF and split its content into chunks.
- Generate and store PDF embeddings in ChromaDB.
- Retrieve the top three relevant chunks for a question.
- Pass the retrieved context to the local Llama model and inspect the answer.

**Deliverables**
- `W5D4_Semantic_Search_ChromaDB/main.py`
- `W5D4_Semantic_Search_ChromaDB/requirements.txt`
- Sample AI/ML PDF in `documents/`
- README documentation and execution evidence.

### Day 5 — Local Q&A Bot: Ollama and ChromaDB

**Focus:** Build an interactive local PDF question-answering application using retrieval-augmented generation (RAG).

**Activities**
- Configure Ollama with the `llama3.2:3b` chat model and `nomic-embed-text` embedding model.
- Allow the user to select a PDF from the `documents/` folder.
- Extract text from the PDF and split it into smaller chunks.
- Generate embeddings and store the chunks in ChromaDB.
- Retrieve the top three relevant chunks for each user question.
- Pass the retrieved context to Llama 3.2 to generate an answer.
- Display source document and page references with the answer.
- Test the interactive question-answering flow and capture evidence.

**Deliverables**
- `W5D5_Local_QA_Bot/main.py`
- `W5D5_Local_QA_Bot/requirements.txt`
- Sample AI/ML PDF in `documents/`
- README documentation and execution evidence.

### Week 5 — Git Workflow and Review

- Used the Week 5 feature branch: `feat/aiml-W5-Satish-Malladad`.
- Organized the work into separate day folders, from `W5D1_Ollama` through `W5D5_Local_QA_Bot`.
- Prepared two descriptive commits per day: one for implementation and one for documentation/evidence.
- Pushed the branch and used pull requests for review and merging.
- Kept generated ChromaDB storage files and other local runtime data out of source control.


---

## Week 6 — LangChain 

**Project:** AI Capstone — Local AI Assistant with Ollama  
**Focus:** Use LangChain to build prompt-based chains, maintain conversation history, work with tools and agents, and create a document chatbot using ChromaDB and local Ollama models.

### Day 1 — LangChain Fundamentals: Chains and Prompts

**Focus:** Build and run basic LangChain chains using prompt templates and a local chat model.

**Activities**
- Configure LangChain to connect to the local Ollama model `llama3.2:3b`.
- Create a `PromptTemplate` and connect it to `ChatOllama` and `StrOutputParser`.
- Run the chain with multiple test questions.
- Implement conversation memory and test a multi-turn conversation.
- Create a basic ReAct agent with a calculator tool and a web-search demonstration tool.
- Run sample agent tasks and capture genuine execution evidence.

**Deliverables**
- `W6D1_LangChain_Fundamentals/main.py`
- `W6D1_LangChain_Fundamentals/requirements.txt`
- README setup instructions and execution evidence.

### Day 2 — LangChain Memory and Conversation History

**Focus:** Maintain conversation context across multiple turns using LangChain memory.

**Activities**
- Connect the local Ollama chat model through LangChain.
- Build a prompt-based chain and test it with different inputs.
- Implement `ConversationBufferMemory` to retain the current conversation history.
- Run multiple conversation turns and check whether earlier context is available.
- Use a ReAct agent with the available calculator and web-search demonstration tools.
- Capture genuine execution evidence.

**Deliverables**
- `W6D2_LangChain_Memory_Conversation_History/main.py`
- `W6D2_LangChain_Memory_Conversation_History/requirements.txt`
- README setup instructions and execution evidence.

### Day 3 — LangChain Tools and Agents

**Focus:** Give a LangChain agent access to tools and test how it selects and uses them.

**Activities**
- Build a LangChain prompt and model chain using `llama3.2:3b`.
- Configure conversation memory for multi-turn interaction.
- Create a ReAct agent with a safe calculator tool and a web-search demonstration tool.
- Test the agent with sample tasks that require tool use.
- Review the agent's responses and capture genuine execution evidence.

**Deliverables**
- `W6D3_LangChain_Tools_Agents/main.py`
- `W6D3_LangChain_Tools_Agents/requirements.txt`
- README setup instructions and execution evidence.

### Day 4 — RAG Pipeline: LangChain and ChromaDB

**Focus:** Build a retrieval-augmented generation pipeline that retrieves relevant document chunks from ChromaDB and supplies them to a local LLM.

**Activities**
- Configure Ollama with `nomic-embed-text` for embeddings and `llama3.2:3b` for answer generation.
- Add sample documents to a ChromaDB collection and generate embeddings.
- Configure cosine similarity search and test retrieval.
- Apply metadata filtering to the vector search.
- Load a PDF, extract its text, and split the text into chunks.
- Store the PDF chunks and embeddings in ChromaDB.
- Retrieve the top three relevant chunks for a question and pass the context to the local LLM.

**Deliverables**
- `W6D4_RAG_LangChain_ChromaDB/main.py`
- `W6D4_RAG_LangChain_ChromaDB/requirements.txt`
- PDF added to `W6D4_RAG_LangChain_ChromaDB/documents/` for testing
- README documentation and execution evidence.

### Day 5 — Week 6 Project: Document Chatbot with LangChain

**Focus:** Combine document loading, chunking, embeddings, vector retrieval, and conversation memory in an interactive PDF question-answering application.

**Activities**
- Allow the user to select a PDF from the `documents/` folder.
- Extract PDF text while retaining source-page metadata.
- Split the extracted text into chunks using a configured chunk size and overlap.
- Generate embeddings with Ollama's `nomic-embed-text` model and store them in ChromaDB.
- Retrieve the top three relevant chunks for each question.
- Use a LangChain prompt and `llama3.2:3b` to generate an answer from the retrieved context.
- Maintain conversation history during the current session.
- Display source document and page references with the answer.
- Test the interactive question-answering flow and capture genuine execution evidence.

**Deliverables**
- `W6D5_Document_Chatbot_LangChain/main.py`
- `W6D5_Document_Chatbot_LangChain/requirements.txt`
- PDF added to `W6D5_Document_Chatbot_LangChain/documents/` for testing
- README documentation and execution evidence.

### Week 6 — Git Workflow and Review

- Organized the Week 6 exercises into separate day folders, from `W6D1_LangChain_Fundamentals` through `W6D5_Document_Chatbot_LangChain`.
- Used Ollama with `llama3.2:3b` for local chat and `nomic-embed-text` for document embeddings.
- Kept generated ChromaDB storage and other local runtime data out of source control.
- Capture and add genuine execution evidence, then commit and submit the work for review according to the internship workflow.

---

---


## Week 7 — Haystack and LlamaIndex

**Project focus:** Explore document retrieval and question answering using Haystack, LlamaIndex, Ollama, LangChain, ChromaDB, LangGraph, CrewAI, and MLflow.

### Day 1 — Haystack Pipeline Architecture

**Focus:** Build a document-processing and question-answering pipeline with Haystack, then compare keyword-based and semantic retrieval.

**Activities**
- Load and process five sample PDF documents.
- Split document content into chunks.
- Build a BM25 retrieval pipeline and a dense-retrieval pipeline.
- Run the same 10 questions through both retrieval approaches.
- Compare retrieval using Precision@3 and save the comparison results.
- Connect an extractive reader to the retrieval pipelines.

**Observed execution:** The pipeline processed five PDFs and ran all 10 questions for both BM25 and dense retrieval. The reported mean Precision@3 was 0.333 for BM25 and 0.333 for dense retrieval.

**Deliverables**
- `W7D1_Haystack_Pipeline_Architecture/`
- `outputs/retrieval_comparison.csv`
- README instructions, self-review notes, and evidence folder.

### Day 2 — Haystack Retrieval: BM25 and Dense Retrieval

**Focus:** Compare lexical BM25 retrieval with embedding-based dense retrieval using a consistent set of questions.

**Activities**
- Prepare sample documents and a Haystack retrieval pipeline.
- Configure BM25 and dense retrieval.
- Run the same evaluation questions against both retrievers.
- Collect retrieved documents and compare Precision@3.
- Save the comparison results for review.

**Deliverables**
- `W7D2_Haystack_Retrieval_BM25_Dense/`
- Retrieval comparison output and project documentation.

**Validation note:** An updated `main.py` was provided to include retriever outputs in the Haystack pipeline result. A successful runtime result has not yet been recorded here.

### Day 3 — LlamaIndex Document Indexing and Querying

**Focus:** Index multiple documents and query them using LlamaIndex with local Ollama models.

**Activities**
- Load the sample source documents.
- Split and index document content.
- Build an in-memory vector index.
- Configure a ChromaDB-backed vector index.
- Use Ollama embeddings and a local chat model for querying.
- Compare query execution across the index configurations.

**Deliverables**
- `W7D3_LlamaIndex_Document_Indexing_Querying/`
- Query results, latency summary, README instructions, and evidence folder.

**Validation note:** The initial run loaded five documents and built both indexes, but the local LLM encountered a memory-allocation error. An updated script was prepared with a smaller context window and output limit; a successful rerun has not yet been recorded here.

### Day 4 —  LlamaIndex + Ollama — Local RAG

**Focus:** Compare the response time and answer quality of two local language models using the same questions.

**Activities**
- Connect to the local Ollama API.
- Compare `llama3.2:3b` and `qwen2.5:3b`.
- Ask both models the same two questions.
- Record response time, prompt token count, generated token count, and model responses.
- Save the comparison in JSON and CSV formats.

**Observed execution:** Both models answered both questions. The recorded total response time was approximately 35.58 seconds for Llama 3.2:3B and 54.13 seconds for Qwen 2.5:3B. These results are specific to this two-question test and do not establish that one model is always faster.

**Deliverables**
- `W7D4_Ollama_Local_LLM_Inference/`
- `outputs/model_comparison.csv`
- `outputs/model_comparison.json`
- `outputs/run_summary.json`

### Day 5 — Multi-Document RAG System

**Focus:** Build a local multi-document RAG application with retrieval, answer generation, grounding verification, agent-based review, and experiment tracking.

**Activities**
- Load five `.txt` or `.md` source documents and split them into chunks.
- Generate embeddings with Ollama and store them in ChromaDB.
- Retrieve relevant chunks for user questions.
- Generate context-grounded answers with a local Ollama model through LangChain.
- Use LangGraph to organize the retrieve → generate → verify workflow.
- Improve the grounding-verification prompt so supported paraphrases are accepted.
- Add an optional CrewAI reviewer using the local Ollama model.
- Track experiment parameters, latency, question count, and output artifacts with MLflow.
- Save question results to `outputs/rag_results.json`.

**Observed execution**
- Five source documents were loaded and six chunks were prepared.
- The three-question test produced `SUPPORTED` for the RAG architecture question, `SUPPORTED` for the ChromaDB metadata question, and `NOT SUPPORTED` for the LangGraph question because the source documents did not contain enough information.
- The optional CrewAI reviewer was tested successfully with local `llama3.2:3b` through Ollama. No OpenAI API key was required after explicitly configuring CrewAI's LLM.
- MLflow experiment tracking initialized and the results artifact was saved.

**Deliverables**
- `W7D5_Multi_Document_RAG_System/`
- `src/rag_app.py` and `run.py`
- `outputs/rag_results.json`
- ChromaDB local index, MLflow tracking data, README instructions, self-review notes, and evidence folder.

### Week 7 — Git Workflow and Review

- Used the Week 7 feature branch: `feat/aiml-W7-Satish-Malladad`.
- Organized the work into separate day folders, from `W7D1_Haystack_Pipeline_Architecture` through `W7D5_Multi_Document_RAG_System`.
- Keep generated vector-store databases, MLflow local tracking data, virtual environments, and other runtime files out of source control unless explicitly required.
- Complete the remaining runtime checks for W7D2 and W7D3, capture genuine execution evidence, update this README, and then prepare the Week 7 commits and pull request.

---

## Week 8 — Production RAG, Evaluation, Deployment, and Capstone

**Project:** AI Capstone — Local AI Assistant with Ollama  
**Focus:** Apply production-oriented practices to RAG systems, evaluate retrieval and answer quality, deploy a Haystack API, improve documentation and tests, and build a local AI research assistant.

### Day 1 — Production RAG: Evaluation & Optimisation

**Focus:** Prepare a RAG application for production-oriented execution using containerisation, CI automation, and a monitoring strategy.

**Activities**
- Containerised the ML API using Docker and added a Dockerfile.
- Added Docker Compose configuration for local service execution.
- Added a GitHub Actions CI workflow for linting, testing, and image-build automation.
- Added environment configuration examples and excluded local secrets from source control.
- Documented a monitoring strategy covering service health, latency, errors, and conditions that may warrant retraining or further investigation.
- Added API tests and reviewed the deployment configuration.

**Deliverables**
- `W8D1_Production_RAG_Deployment_Starter/`
- `Dockerfile` and `docker-compose.yml`
- GitHub Actions workflow under `.github/workflows/`
- `docs/monitoring-strategy.md`
- `tests/test_api.py`, setup documentation, and self-review notes.

### Day 2 — RAG Evaluation with Ragas Framework

**Focus:** Evaluate a retrieval-augmented generation pipeline using RAGAS metrics and record baseline evaluation results.

**Activities**
- Prepared a RAG evaluation dataset with question-and-answer pairs and supporting context.
- Implemented the evaluation pipeline using the RAGAS framework.
- Evaluated the pipeline using faithfulness, answer relevancy, context precision, and context recall.
- Saved evaluation inputs and result artifacts in structured formats for inspection and comparison.
- Documented the evaluation workflow and reviewed the results.

**Deliverables**
- `W8D2_RAGAS_Evaluation_Starter/`
- `ragas_pipeline.py`
- `knowledge_base.txt` and `qa_pairs.json`
- `outputs/baseline_results.csv` and `outputs/baseline_results.json`
- README instructions, self-review notes, and evidence.

### Day 3 — Deployment: Haystack API on Railway

**Focus:** Build and evaluate a Haystack retrieval pipeline using BM25 and dense retrieval, with the task oriented toward API deployment on Railway.

**Activities**
- Built a Haystack pipeline to process PDF documents and prepare them for retrieval.
- Added five PDF documents to the evaluation corpus.
- Implemented BM25 retrieval and ran the evaluation questions.
- Implemented dense retrieval and compared its retrieval results with BM25 using the same question set.
- Added scripts and output structures for retrieval scoring and comparison.
- Prepared the Railway deployment configuration and application entry point.

**Deliverables**
- `W8D3_Haystack_Railway_Starter/`
- Haystack application and pipeline modules under `app/`
- `run_evaluation.py` and `score_precision.py`
- `data/relevance_judgements.csv` and PDF files under `data/pdfs/`
- Railway configuration, requirements, README instructions, self-review notes, and evidence.

**Validation note:** The evaluation scripts and result artifacts were prepared as part of the task. Any final metric values should be taken from the generated evaluation output rather than assumed from the task description.

### Day 4 — Documentation, Testing & Code Review

**Focus:** Improve project maintainability through structured documentation, API contract tests, and code review.

**Activities**
- Prepared reusable project-documentation and API-documentation templates.
- Added testing and release notes describing the validation workflow.
- Implemented API contract tests for the assigned project interface.
- Reviewed the documentation and code structure using the self-review checklist.
- Recorded the documentation and testing work for mentor review.

**Deliverables**
- `W8D4_Documentation_Testing_CodeReview_Starter/`
- `docs/PROJECT_DOCUMENTATION_TEMPLATE.md`
- `docs/API_DOCUMENTATION_TEMPLATE.md`
- `docs/TESTING_AND_RELEASE_NOTES.md`
- `tests_w8d4/test_api_contract.py`
- README instructions and self-review notes.

### Day 5 — 2M Capstone: Local AI Research Assistant

**Focus:** Implement a local AI research assistant prototype with a modular application structure, configurable settings, RAG functionality, and tests.

**Activities**
- Created the application structure and configuration module for the local research assistant.
- Implemented the application entry point, RAG functionality, and request/response schemas.
- Added a command-line interface for interacting with the assistant.
- Added sample research content for local retrieval and question answering.
- Added API and schema tests.
- Documented the system architecture and reviewed the implementation.

**Deliverables**
- `W8D5_Local_AI_Research_Assistant_Starter/`
- Application modules: `app/main.py`, `app/cli.py`, `app/config.py`, `app/rag.py`, and `app/schemas.py`
- `data/research/sample_rag_overview.md`
- `docs/ARCHITECTURE.md`
- `tests/test_api.py` and `tests/test_schemas.py`
- Requirements, README instructions, self-review notes, and evidence.

### Week 8 — Git Workflow and Review

- Used the Week 8 feature branch: `feat/aiml-W8-Satish-Malladad`.
- Organized the work into five daily task folders, from W8D1 through W8D5.
- Created two descriptive commits for each day: one implementation commit and one documentation/evidence commit, for 10 daily commits in total.
- Synced the branch with its remote tracking branch, then pushed the completed Week 8 branch to GitHub.
- Kept local environment files, generated databases, and unrelated working files out of the Week 8 commits.
- The Week 8 branch was pushed successfully. Pull-request creation still requires resolving the GitHub permission validation message shown in the repository interface.

---

## Updated Learning Summary

- **Week 1:** Project setup, repository and codebase exploration, data-flow understanding, sample-data loading, and producing an initial application output.
- **Week 2:** Exploratory data analysis, missing-value handling, feature engineering, scaling, and assembling an end-to-end preprocessing pipeline.
- **Week 3:** Baseline model training, classification and scoring, decision-tree interpretability, best-model selection, and planning a vector-memory enhancement.
- **Week 4:** Cross-validation, hyperparameter tuning, evaluation metrics, beginning the vector-memory enhancement, and packaging a model behind a FastAPI service.
- **Week 5:** Local LLM inference with Ollama, prompt engineering, document embeddings, ChromaDB vector search, metadata filtering, PDF retrieval, and an interactive local PDF Q&A bot.
- **Week 6:** LangChain prompt templates and chains, conversation memory, tools and ReAct agents, ChromaDB-based RAG, and an interactive document chatbot with source-page references.
- **Week 7:** Haystack BM25 and dense retrieval, LlamaIndex document indexing, local Ollama model comparison, and a multi-document RAG workflow using LangChain, ChromaDB, LangGraph, CrewAI, and MLflow.
- **Week 8:** Production-oriented RAG deployment with Docker and GitHub Actions, RAGAS evaluation, Haystack BM25 and dense-retrieval comparison, documentation and API testing, and a local AI research assistant capstone.

---

## Notes

- Activity names and deliverables are transcribed from the internship-portal screenshots provided.
- The portal's lesson titles and task descriptions are not always identical; where they differ, both the displayed lesson title and the task focus are retained.
- The Week 4 portal indicates 6/6 lessons completed, but the screenshots provided show Days 1–5 only. No details have been invented for an unseen sixth lesson.
- Deliverables above are the deliverables specified by the portal. Their listing does not independently verify that each file exists in the repository.
- Add subsequent weeks to this same README as their activity screenshots and completion details become available.
- Week 6 execution evidence should be captured from actual runs; the deliverable descriptions do not claim that screenshots or runtime results have already been verified.
