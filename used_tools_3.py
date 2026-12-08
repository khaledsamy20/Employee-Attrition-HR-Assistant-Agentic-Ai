import os
import json
import joblib
import chromadb
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent

# Neo4j Aura gives every instance a credentials file with a different name
# (Neo4j-<id>-Created-<date>.txt). Load whichever .txt file is in ./neo4j
# so a new instance works without editing the code.
_neo4j_files = sorted((BASE_DIR / "neo4j").glob("*.txt"))
if _neo4j_files:
    load_dotenv(_neo4j_files[0])
load_dotenv(BASE_DIR / ".env", override=False)

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

CHROMA_DIR = str(BASE_DIR / "chroma_hr_db")
MODELS_DIR = BASE_DIR / "models"
COLLECTION_NAME = "hr_policies_and_retention"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_embedding_model = None
_chroma_collection = None
_ml_artifact = None


def _get_chroma_collection():
    global _embedding_model, _chroma_collection
    if _embedding_model is None:
        local_only = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
        model_kwargs = {"local_files_only": True} if local_only else {}
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs=model_kwargs,
            encode_kwargs={"normalize_embeddings": True},
        )
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        try:
            _chroma_collection = client.get_collection(name=COLLECTION_NAME)
        except Exception:
            collections = client.list_collections()
            if not collections:
                raise RuntimeError(f"No ChromaDB collections found in {CHROMA_DIR}")
            _chroma_collection = collections[0]
    return _embedding_model, _chroma_collection


def _get_neo4j_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def _load_ml_pipeline():
    global _ml_artifact
    if _ml_artifact is not None:
        return _ml_artifact

    candidates = sorted(
        list(MODELS_DIR.glob("*.joblib")) + list(MODELS_DIR.glob("*.pkl"))
    )
    if not candidates:
        raise FileNotFoundError(f"No saved .joblib or .pkl ML model found in {MODELS_DIR}")

    for path in candidates:
        loaded = joblib.load(path)
        if isinstance(loaded, dict) and ("model" in loaded or "pipeline" in loaded):
            _ml_artifact = {
                "model": loaded.get("pipeline") or loaded.get("model"),
                "preprocessor": loaded.get("preprocessor"),
                "threshold": float(loaded.get("threshold", 0.5)),
                "features": (
                    loaded.get("feature_columns")
                    or loaded.get("feature_names")
                    or loaded.get("features")
                ),
                "model_file": path.name,
            }
            return _ml_artifact
        elif hasattr(loaded, "predict_proba"):
            _ml_artifact = {
                "model": loaded,
                "preprocessor": None,
                "threshold": 0.5,
                "features": getattr(loaded, "feature_names_in_", None),
                "model_file": path.name,
            }
            return _ml_artifact

    raise RuntimeError(f"Could not find a valid classifier inside {MODELS_DIR}")


def _fetch_employee_from_neo4j(employee_id: int) -> Optional[Dict[str, Any]]:
    cypher = """
    MATCH (e:Employee {employee_id: $emp_id})
    OPTIONAL MATCH (e)-[:worked_in]->(d:Department)
    OPTIONAL MATCH (e)-[:has_role]->(r:JobRole)
    OPTIONAL MATCH (e)-[:studied]->(ed:EducationField)
    RETURN properties(e) AS emp,
           d.name AS Department,
           r.name AS JobRole,
           ed.name AS EducationField
    """
    driver = _get_neo4j_driver()
    try:
        with driver.session() as session:
            record = session.run(cypher, emp_id=int(employee_id)).single()
            if not record or not record["emp"]:
                return None
            profile = dict(record["emp"])
            if record["Department"] and "Department" not in profile:
                profile["Department"] = record["Department"]
            if record["JobRole"] and "JobRole" not in profile:
                profile["JobRole"] = record["JobRole"]
            if record["EducationField"] and "EducationField" not in profile:
                profile["EducationField"] = record["EducationField"]
            return profile
    finally:
        driver.close()


@tool
def search_hr_policies(
    query: str,
    top_k: int = 3,
    category: Optional[str] = None,
) -> str:
    """
    Retrieve company HR policies, retention programs, overtime/burnout guidelines,
    promotion criteria, and employee development documents from the local ChromaDB folder.

    Args:
        query: Search question or keywords about HR rules, retention, burnout, or promotion.
        top_k: Number of top matching passages to return (default 3).
        category: Optional file stem filter (e.g., 'hr_policies', 'retention_guidelines', 'overtime_burnout_guidelines').
    """
    try:
        embedder, collection = _get_chroma_collection()
        q_emb = embedder.embed_query(query)
        kwargs: Dict[str, Any] = {
            "query_embeddings": [q_emb],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if category:
            kwargs["where"] = {"category": category}

        res = collection.query(**kwargs)
        passages = []
        for doc, meta, dist in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            passages.append({
                "source": meta.get("source"),
                "section": meta.get("h2_section") or meta.get("h1_title") or "General",
                "cosine_similarity": round(1.0 - float(dist), 4),
                "content": doc,
            })

        return json.dumps({
            "status": "success",
            "tool": "search_hr_policies",
            "query": query,
            "results_count": len(passages),
            "passages": passages,
        }, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({
            "status": "error",
            "tool": "search_hr_policies",
            "error": str(exc),
        }, ensure_ascii=False)


@tool
def query_hr_graph(
    employee_id: Optional[int] = None,
    department: Optional[str] = None,
    job_role: Optional[str] = None,
    limit: int = 10,
) -> str:
    """
    Query Neo4j for employees by department or job role, or retrieve a specific
    employee's stored profile data. The graph does not store attrition outcomes;
    for an employee's attrition risk use predict_employee_attrition.

    Args:
        employee_id: Employee ID used to inspect an employee and their department, role, and education field.
        department: Filter employees and roles by Department name (e.g., 'Sales', 'Research & Development').
        job_role: Filter employees by JobRole name (e.g., 'Sales Executive', 'Laboratory Technician').
        limit: Maximum records to return (default 10).
    """
    if not any([employee_id is not None, department, job_role]):
        return json.dumps({
            "status": "missing_input",
            "tool": "query_hr_graph",
            "message": "Please provide at least one filter: employee_id, department, or job_role.",
        }, ensure_ascii=False)

    driver = None
    try:
        driver = _get_neo4j_driver()
        with driver.session() as session:
            output: Dict[str, Any] = {"status": "success", "tool": "query_hr_graph"}

            if employee_id is not None:
                emp_query = """
                MATCH (e:Employee {employee_id: $emp_id})
                OPTIONAL MATCH (e)-[:worked_in]->(d:Department)
                OPTIONAL MATCH (e)-[:has_role]->(r:JobRole)
                OPTIONAL MATCH (e)-[:studied]->(ed:EducationField)
                RETURN properties(e) AS employee,
                       d.name AS department,
                       r.name AS job_role,
                       ed.name AS education_field
                """
                rec = session.run(emp_query, emp_id=int(employee_id)).single()
                if not rec or not rec["employee"]:
                    return json.dumps({
                        "status": "not_found",
                        "tool": "query_hr_graph",
                        "message": f"No employee found in Neo4j with employee_id={employee_id}.",
                    }, ensure_ascii=False)

                output["employee_record"] = {
                    "profile": dict(rec["employee"]),
                    "department": rec["department"],
                    "job_role": rec["job_role"],
                    "education_field": rec["education_field"],
                }

            if department or job_role:
                rel_query = """
                MATCH (e:Employee)
                OPTIONAL MATCH (e)-[:worked_in]->(d:Department)
                OPTIONAL MATCH (e)-[:has_role]->(r:JobRole)
                WITH e, d, r
                WHERE ($dept IS NULL OR toLower(d.name) CONTAINS toLower($dept))
                  AND ($role IS NULL OR toLower(r.name) CONTAINS toLower($role))
                RETURN e.employee_id AS employee_id,
                       d.name AS department,
                       r.name AS job_role,
                       e.MonthlyIncome AS monthly_income,
                       e.OverTime AS overtime,
                       e.YearsAtCompany AS years_at_company
                LIMIT $limit
                """
                rows = session.run(rel_query, dept=department, role=job_role, limit=int(limit)).data()
                output["matched_employees"] = rows

            return json.dumps(output, ensure_ascii=False, default=str)
    except Exception as exc:
        return json.dumps({
            "status": "error",
            "tool": "query_hr_graph",
            "error": str(exc),
        }, ensure_ascii=False)
    finally:
        if driver is not None:
            driver.close()


@tool
def predict_employee_attrition(
    employee_id: Optional[int] = None,
    employee_data: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Predict employee attrition probability and risk segment using the saved ML model in ./models.
    If employee_data is not provided by the user, automatically retrieves the employee's features
    from Neo4j using employee_id. If neither is provided, asks for the missing identifier or features.

    Args:
        employee_id: Employee ID used to look up employee attributes from Neo4j when employee_data is omitted.
        employee_data: Dictionary of employee attributes (Age, MonthlyIncome, OverTime, JobRole, etc.).
    """
    try:
        data_source = "user_provided"
        record = dict(employee_data) if employee_data else None

        if not record:
            if employee_id is None:
                return json.dumps({
                    "status": "missing_input",
                    "tool": "predict_employee_attrition",
                    "message": "Missing employee information. Please provide either employee_id (to fetch from Neo4j) or employee_data features.",
                }, ensure_ascii=False)

            record = _fetch_employee_from_neo4j(employee_id)
            if not record:
                return json.dumps({
                    "status": "not_found",
                    "tool": "predict_employee_attrition",
                    "message": f"Employee {employee_id} was not found in Neo4j. Please provide a valid employee_id or supply employee features directly.",
                }, ensure_ascii=False)
            data_source = f"neo4j (employee_id={employee_id})"

        artifact = _load_ml_pipeline()
        model = artifact["model"]
        preprocessor = artifact["preprocessor"]
        threshold = artifact["threshold"]

        drop_cols = ["Attrition", "EmployeeCount", "Over18", "StandardHours", "EmployeeNumber", "employee_id"]
        clean_record = {k: v for k, v in record.items() if k not in drop_cols}

        df = pd.DataFrame([clean_record])

        # Normalize OverTime ("Yes"/"No" -> 1/0) and numeric strings from Neo4j
        if "OverTime" in df.columns:
            ot_map = {"Yes": 1, "No": 0, "1": 1, "0": 0, 1: 1, 0: 0}
            df["OverTime"] = df["OverTime"].map(ot_map)

        categorical_cols = {
            "BusinessTravel",
            "Department",
            "EducationField",
            "Gender",
            "JobRole",
            "MaritalStatus",
        }
        for col in df.columns:
            if col not in categorical_cols and col != "OverTime":
                df[col] = pd.to_numeric(df[col], errors="coerce")


        if artifact["features"] is not None:
            expected_cols = list(artifact["features"])
            missing_cols = [
                c for c in expected_cols
                if c not in df.columns or pd.isna(df[c]).any()
            ]
            if missing_cols:
                return json.dumps({
                    "status": "missing_input",
                    "tool": "predict_employee_attrition",
                    "message": f"Missing required employee features for prediction: {missing_cols}",
                    "missing_features": missing_cols,
                }, ensure_ascii=False)
            df = df[expected_cols]

        X = preprocessor.transform(df) if preprocessor is not None else df
        prob = float(model.predict_proba(X)[0][1])
        pred_label = "Yes" if prob >= threshold else "No"

        if prob >= max(threshold, 0.65):
            risk_segment = "High Risk"
        elif prob >= threshold * 0.7:
            risk_segment = "Medium Risk"
        else:
            risk_segment = "Low Risk"

        return json.dumps({
            "status": "success",
            "tool": "predict_employee_attrition",
            "data_source": data_source,
            "model_used": artifact["model_file"],
            "attrition_probability": round(prob, 4),
            "threshold": round(threshold, 4),
            "predicted_attrition": pred_label,
            "risk_segment": risk_segment,
            "key_inputs": {
                k: clean_record.get(k)
                for k in ["Age", "Department", "JobRole", "MonthlyIncome", "OverTime", "YearsAtCompany"]
                if k in clean_record
            },
        }, ensure_ascii=False, default=str)
    except Exception as exc:
        return json.dumps({
            "status": "error",
            "tool": "predict_employee_attrition",
            "error": str(exc),
        }, ensure_ascii=False)