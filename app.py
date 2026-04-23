"""
AI Resume Screening System with Responsible AI Features
Trained on real resume dataset with 25 job categories (1,129 resumes from HuggingFace).
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import base64

try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    import fitz as pymupdf
    PYMUPDF_SUPPORT = True
except ImportError:
    PYMUPDF_SUPPORT = False

try:
    import pdfplumber
    PDFPLUMBER_SUPPORT = True
except ImportError:
    PDFPLUMBER_SUPPORT = False

try:
    import pytesseract
    from PIL import Image
    OCR_SUPPORT = True
except ImportError:
    OCR_SUPPORT = False

try:
    from pdf2image import convert_from_bytes
    PDF2IMAGE_SUPPORT = True
except ImportError:
    PDF2IMAGE_SUPPORT = False

# Optional explainability libraries
try:
    import shap
    SHAP_SUPPORT = True
except ImportError:
    SHAP_SUPPORT = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline

# ============================================================================
# Configuration
# ============================================================================

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "training_data.csv")

GENDER_WORDS = {
    'male': ['he', 'him', 'his', 'himself', 'mr', 'sir', 'gentleman', 'boy', 'man', 'father', 'son', 'brother'],
    'female': ['she', 'her', 'hers', 'herself', 'ms', 'mrs', 'miss', 'madam', 'lady', 'girl', 'woman', 'mother', 'daughter', 'sister']
}

SKILLS_DATABASE = {
    # Programming Languages
    'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust', 'php', 'swift', 'kotlin',
    'typescript', 'scala', 'r', 'matlab', 'verilog', 'vhdl', 'bash', 'abap', 'solidity',
    # Web / Frontend
    'html', 'css', 'react', 'angular', 'vue', 'node.js', 'nodejs', 'express', 'next.js',
    'django', 'flask', 'fastapi', 'spring', 'spring boot', 'asp.net', 'mvc',
    # Databases
    'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'oracle', 'cassandra', 'dynamodb',
    'sqlite', 'hbase', 'sql server', 'pl/sql', 'nosql', 'database administration',
    # Cloud & DevOps
    'aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes', 'jenkins', 'terraform',
    'ansible', 'ci/cd', 'devops', 'helm', 'argocd', 'cloudformation',
    # Data Science / ML
    'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'scikit-learn',
    'pandas', 'numpy', 'nlp', 'computer vision', 'xgboost', 'keras',
    # Big Data
    'hadoop', 'hive', 'spark', 'mapreduce', 'hdfs', 'pig', 'kafka', 'hbase', 'scala',
    'etl', 'informatica', 'datastage', 'ssis', 'data warehousing',
    # Version Control / Tools
    'git', 'github', 'gitlab', 'jira', 'confluence', 'postman', 'swagger',
    # OS / Networking
    'linux', 'unix', 'networking', 'cybersecurity', 'firewall', 'vpn', 'cisco',
    'penetration testing', 'siem', 'ethical hacking', 'encryption',
    # BI / Analytics
    'power bi', 'tableau', 'excel', 'sap', 'salesforce', 'erp',
    # Process / Management
    'agile', 'scrum', 'project management', 'pmp', 'prince2', 'ms project', 'risk management',
    'leadership', 'communication', 'teamwork', 'requirements gathering', 'business analysis',
    # Testing
    'selenium', 'junit', 'testing', 'qa', 'test automation', 'jmeter', 'appium',
    'cypress', 'playwright', 'api testing',
    # Engineering / CAD
    'autocad', 'solidworks', 'ansys', 'catia', 'circuit design', 'embedded systems',
    'plc', 'scada', 'microcontroller', 'manufacturing', 'staad pro', 'revit',
    # Finance / Accounting
    'accounting', 'auditing', 'taxation', 'financial modeling', 'investment', 'valuation', 'cfa', 'cpa',
    # Sales / HR
    'customer service', 'sales', 'crm', 'negotiation', 'b2b', 'b2c',
    'recruitment', 'talent acquisition', 'payroll', 'employee relations', 'hrms',
    # Design / Media
    'photoshop', 'illustrator', 'figma', 'sketch', 'ui', 'ux', 'graphic design',
    'after effects', 'premiere pro', 'video editing',
    # Marketing
    'content writing', 'seo', 'social media', 'digital marketing', 'google analytics', 'branding',
    # Blockchain
    'blockchain', 'ethereum', 'smart contracts', 'web3', 'hyperledger', 'defi', 'nft',
    # Education
    'teaching', 'curriculum', 'lesson plan', 'e-learning', 'training',
    # Healthcare
    'healthcare', 'clinical', 'medical', 'nursing', 'pharmacy', 'diagnosis',
    # Legal
    'legal', 'litigation', 'contract', 'compliance', 'advocacy', 'law',
    # Fitness
    'fitness', 'personal training', 'nutrition', 'wellness', 'yoga', 'physical therapy',
    # Civil / Construction
    'construction', 'civil engineering', 'architecture', 'blueprint', 'site management', 'structural design',
    # Supply Chain
    'supply chain', 'logistics', 'procurement', 'inventory', 'operations',
    # SAP
    'sap s/4hana', 'sap mm', 'sap fi', 'sap sd', 'bapi', 'idoc',
}

# ============================================================================
# Category → Skills mapping (25 real categories from HuggingFace dataset)
# ============================================================================

CATEGORY_SKILLS = {
    'Java Developer': {
        'primary': ['java', 'spring', 'spring boot', 'hibernate', 'maven', 'j2ee'],
        'secondary': ['sql', 'git', 'linux', 'docker', 'aws', 'agile', 'junit'],
        'keywords': ['java', 'developer', 'backend', 'microservices', 'spring', 'api', 'object-oriented', 'enterprise']
    },
    'Testing': {
        'primary': ['selenium', 'junit', 'testing', 'qa', 'test automation', 'jmeter'],
        'secondary': ['java', 'python', 'sql', 'git', 'agile', 'postman'],
        'keywords': ['testing', 'qa', 'quality', 'test', 'bug', 'defect', 'automation', 'manual', 'regression', 'selenium']
    },
    'DevOps Engineer': {
        'primary': ['docker', 'kubernetes', 'jenkins', 'terraform', 'ansible', 'ci/cd', 'devops'],
        'secondary': ['python', 'bash', 'linux', 'aws', 'azure', 'gcp', 'git'],
        'keywords': ['devops', 'deployment', 'pipeline', 'automation', 'infrastructure', 'cloud', 'containers', 'orchestration']
    },
    'Python Developer': {
        'primary': ['python', 'django', 'flask', 'fastapi', 'pandas', 'numpy'],
        'secondary': ['sql', 'git', 'linux', 'aws', 'docker', 'rest', 'javascript'],
        'keywords': ['python', 'developer', 'backend', 'api', 'scripting', 'automation', 'data', 'web']
    },
    'Web Designing': {
        'primary': ['html', 'css', 'javascript', 'react', 'angular', 'vue', 'figma'],
        'secondary': ['typescript', 'node.js', 'git', 'photoshop', 'illustrator', 'ui', 'ux'],
        'keywords': ['web', 'design', 'frontend', 'ui', 'ux', 'responsive', 'website', 'interface', 'html', 'css']
    },
    'HR': {
        'primary': ['recruitment', 'talent acquisition', 'employee relations', 'payroll', 'hrms'],
        'secondary': ['excel', 'communication', 'leadership', 'erp', 'salesforce'],
        'keywords': ['hr', 'human resources', 'recruitment', 'hiring', 'talent', 'employee', 'onboarding', 'payroll', 'benefits', 'performance']
    },
    'Hadoop': {
        'primary': ['hadoop', 'hive', 'spark', 'mapreduce', 'hdfs', 'pig', 'hbase'],
        'secondary': ['python', 'java', 'sql', 'linux', 'kafka', 'scala'],
        'keywords': ['hadoop', 'big data', 'distributed', 'hive', 'spark', 'mapreduce', 'data processing', 'cluster']
    },
    'Data Science': {
        'primary': ['machine learning', 'python', 'pandas', 'numpy', 'scikit-learn', 'deep learning'],
        'secondary': ['tensorflow', 'pytorch', 'sql', 'tableau', 'r', 'nlp', 'computer vision'],
        'keywords': ['data science', 'machine learning', 'analysis', 'model', 'statistics', 'prediction', 'ai', 'algorithm']
    },
    'Mechanical Engineer': {
        'primary': ['autocad', 'solidworks', 'matlab', 'ansys', 'catia', 'manufacturing'],
        'secondary': ['c++', 'python', 'project management', 'supply chain'],
        'keywords': ['mechanical', 'engineering', 'design', 'manufacturing', 'cad', 'production', 'thermal', 'fluid', 'machine']
    },
    'Sales': {
        'primary': ['sales', 'crm', 'negotiation', 'b2b', 'b2c', 'salesforce'],
        'secondary': ['excel', 'communication', 'customer service', 'leadership', 'marketing'],
        'keywords': ['sales', 'revenue', 'target', 'quota', 'customer', 'account', 'territory', 'pipeline', 'deal', 'prospect']
    },
    'Operations Manager': {
        'primary': ['operations', 'supply chain', 'logistics', 'project management', 'erp'],
        'secondary': ['excel', 'leadership', 'communication', 'sql', 'tableau'],
        'keywords': ['operations', 'process', 'efficiency', 'management', 'supply chain', 'logistics', 'kpi', 'workflow']
    },
    'ETL Developer': {
        'primary': ['etl', 'informatica', 'datastage', 'ssis', 'sql', 'data warehousing'],
        'secondary': ['python', 'java', 'oracle', 'sql server', 'tableau', 'hadoop'],
        'keywords': ['etl', 'data pipeline', 'extraction', 'transformation', 'loading', 'data warehouse', 'integration', 'reporting']
    },
    'Blockchain': {
        'primary': ['blockchain', 'ethereum', 'solidity', 'smart contracts', 'web3', 'hyperledger'],
        'secondary': ['python', 'javascript', 'node.js', 'cryptography', 'defi', 'nft'],
        'keywords': ['blockchain', 'crypto', 'decentralized', 'smart contract', 'ethereum', 'defi', 'web3', 'distributed ledger']
    },
    'Arts': {
        'primary': ['photoshop', 'illustrator', 'content writing', 'video editing', 'after effects'],
        'secondary': ['social media', 'communication', 'premiere pro', 'figma'],
        'keywords': ['art', 'artist', 'creative', 'performance', 'music', 'film', 'theatre', 'paint', 'sculpture', 'gallery', 'photography']
    },
    'Database': {
        'primary': ['sql', 'mysql', 'postgresql', 'oracle', 'mongodb', 'redis', 'database administration'],
        'secondary': ['python', 'linux', 'aws', 'performance tuning', 'backup', 'pl/sql'],
        'keywords': ['database', 'dba', 'query', 'schema', 'indexing', 'backup', 'replication', 'performance', 'sql', 'nosql']
    },
    'Health and fitness': {
        'primary': ['fitness', 'personal training', 'nutrition', 'wellness', 'yoga', 'physical therapy'],
        'secondary': ['leadership', 'communication', 'customer service'],
        'keywords': ['fitness', 'trainer', 'gym', 'health', 'workout', 'exercise', 'coaching', 'strength', 'cardio', 'athlete', 'wellness']
    },
    'Electrical Engineering': {
        'primary': ['circuit design', 'embedded systems', 'matlab', 'plc', 'autocad', 'power systems'],
        'secondary': ['python', 'c++', 'verilog', 'vhdl', 'microcontroller'],
        'keywords': ['electrical', 'circuit', 'embedded', 'power', 'electronics', 'pcb', 'control', 'automation', 'plc', 'scada']
    },
    'PMO': {
        'primary': ['project management', 'pmp', 'prince2', 'agile', 'scrum', 'ms project'],
        'secondary': ['excel', 'powerpoint', 'leadership', 'communication', 'risk management'],
        'keywords': ['pmo', 'project management', 'governance', 'portfolio', 'program', 'delivery', 'scheduling', 'stakeholder', 'milestone']
    },
    'Business Analyst': {
        'primary': ['requirements gathering', 'business analysis', 'sql', 'excel', 'tableau', 'jira'],
        'secondary': ['python', 'power bi', 'agile', 'scrum', 'erp', 'bpmn'],
        'keywords': ['business analyst', 'requirements', 'analysis', 'process', 'stakeholder', 'documentation', 'workflow', 'gap analysis']
    },
    'DotNet Developer': {
        'primary': ['c#', '.net', 'asp.net', 'mvc', 'entity framework', 'visual studio'],
        'secondary': ['sql', 'javascript', 'azure', 'git', 'react', 'angular'],
        'keywords': ['dotnet', '.net', 'c#', 'developer', 'asp.net', 'backend', 'microsoft', 'web api', 'microservices']
    },
    'Automation Testing': {
        'primary': ['selenium', 'appium', 'cypress', 'playwright', 'test automation', 'python'],
        'secondary': ['java', 'javascript', 'jenkins', 'git', 'jira', 'api testing'],
        'keywords': ['automation', 'testing', 'selenium', 'framework', 'scripts', 'regression', 'continuous testing', 'qa automation']
    },
    'Network Security Engineer': {
        'primary': ['cybersecurity', 'networking', 'firewall', 'penetration testing', 'siem', 'linux'],
        'secondary': ['python', 'bash', 'cisco', 'ethical hacking', 'encryption', 'vpn'],
        'keywords': ['security', 'network', 'cybersecurity', 'firewall', 'threat', 'vulnerability', 'penetration', 'soc', 'incident response']
    },
    'Civil Engineer': {
        'primary': ['autocad', 'staad pro', 'construction', 'site management', 'structural design'],
        'secondary': ['project management', 'excel', 'revit', 'primavera'],
        'keywords': ['civil', 'structural', 'construction', 'bridge', 'infrastructure', 'site', 'foundation', 'concrete', 'survey']
    },
    'SAP Developer': {
        'primary': ['sap', 'abap', 'sap s/4hana', 'sap mm', 'sap fi', 'sap sd'],
        'secondary': ['sql', 'java', 'python', 'erp', 'bapi', 'idoc'],
        'keywords': ['sap', 'abap', 'erp', 'module', 'configuration', 'implementation', 'consultant', 'integration', 'customization']
    },
    'Advocate': {
        'primary': ['legal', 'litigation', 'contract', 'compliance', 'advocacy', 'law'],
        'secondary': ['communication', 'negotiation', 'research', 'drafting'],
        'keywords': ['lawyer', 'attorney', 'court', 'case', 'legal', 'law', 'judge', 'client', 'counsel', 'dispute', 'advocate']
    },
}

# ============================================================================
# Job Listings — mapped to real 25 dataset categories
# ============================================================================

JOB_LISTINGS = {
    # Java Developer
    "Java Backend Developer": {"category": "Java Developer", "required_skills": ["java", "spring boot", "sql", "git"], "preferred_skills": ["docker", "aws", "hibernate", "agile"], "keywords": ["java", "backend", "spring", "microservices", "api"]},
    "Java Software Engineer": {"category": "Java Developer", "required_skills": ["java", "maven", "sql", "spring"], "preferred_skills": ["kubernetes", "linux", "junit", "j2ee"], "keywords": ["java", "developer", "enterprise", "object-oriented", "rest"]},

    # Testing
    "QA Engineer": {"category": "Testing", "required_skills": ["selenium", "testing", "qa", "sql"], "preferred_skills": ["python", "java", "jira", "agile"], "keywords": ["testing", "qa", "quality", "test", "bug", "defect"]},
    "Test Automation Engineer": {"category": "Testing", "required_skills": ["selenium", "test automation", "qa"], "preferred_skills": ["java", "jenkins", "git", "postman"], "keywords": ["automation", "testing", "selenium", "regression", "framework"]},

    # DevOps Engineer
    "DevOps Engineer": {"category": "DevOps Engineer", "required_skills": ["docker", "kubernetes", "jenkins", "linux"], "preferred_skills": ["terraform", "ansible", "aws", "python"], "keywords": ["devops", "deployment", "pipeline", "containers", "ci/cd"]},
    "Cloud DevOps Engineer": {"category": "DevOps Engineer", "required_skills": ["ci/cd", "docker", "aws", "terraform"], "preferred_skills": ["kubernetes", "ansible", "bash", "gcp"], "keywords": ["cloud", "devops", "infrastructure", "automation", "orchestration"]},

    # Python Developer
    "Python Backend Developer": {"category": "Python Developer", "required_skills": ["python", "django", "sql", "git"], "preferred_skills": ["aws", "docker", "flask", "rest"], "keywords": ["python", "backend", "api", "django", "developer"]},
    "Python Automation Engineer": {"category": "Python Developer", "required_skills": ["python", "pandas", "numpy", "git"], "preferred_skills": ["linux", "aws", "flask", "fastapi"], "keywords": ["python", "scripting", "automation", "data", "web"]},

    # Web Designing
    "Frontend Developer": {"category": "Web Designing", "required_skills": ["html", "css", "javascript", "react"], "preferred_skills": ["typescript", "figma", "node.js", "git"], "keywords": ["frontend", "web", "ui", "responsive", "css", "react"]},
    "UI/UX Designer": {"category": "Web Designing", "required_skills": ["figma", "html", "css", "ui", "ux"], "preferred_skills": ["javascript", "angular", "vue", "photoshop"], "keywords": ["design", "wireframe", "prototype", "interface", "user experience"]},

    # HR
    "HR Manager": {"category": "HR", "required_skills": ["recruitment", "payroll", "employee relations", "communication"], "preferred_skills": ["hrms", "excel", "erp", "leadership"], "keywords": ["hr", "recruitment", "talent", "employee", "onboarding"]},
    "Technical Recruiter": {"category": "HR", "required_skills": ["recruitment", "talent acquisition", "communication"], "preferred_skills": ["salesforce", "excel", "leadership"], "keywords": ["recruiter", "hiring", "sourcing", "candidate", "screening"]},

    # Hadoop
    "Big Data Engineer": {"category": "Hadoop", "required_skills": ["hadoop", "spark", "hive", "sql"], "preferred_skills": ["python", "kafka", "scala", "linux"], "keywords": ["big data", "hadoop", "distributed", "data processing", "cluster"]},
    "Hadoop Developer": {"category": "Hadoop", "required_skills": ["hadoop", "hive", "mapreduce", "hdfs"], "preferred_skills": ["pig", "hbase", "java", "sql"], "keywords": ["hadoop", "hive", "mapreduce", "hdfs", "data"]},

    # Data Science
    "Data Scientist": {"category": "Data Science", "required_skills": ["machine learning", "python", "pandas", "scikit-learn"], "preferred_skills": ["tensorflow", "sql", "tableau", "nlp"], "keywords": ["data science", "machine learning", "model", "prediction", "analysis"]},
    "ML Engineer": {"category": "Data Science", "required_skills": ["machine learning", "python", "deep learning", "numpy"], "preferred_skills": ["pytorch", "tensorflow", "docker", "sql"], "keywords": ["machine learning", "ai", "model", "algorithm", "neural network"]},

    # Mechanical Engineer
    "Mechanical Design Engineer": {"category": "Mechanical Engineer", "required_skills": ["autocad", "solidworks", "matlab"], "preferred_skills": ["ansys", "catia", "c++", "project management"], "keywords": ["mechanical", "design", "cad", "manufacturing", "engineering"]},
    "Manufacturing Engineer": {"category": "Mechanical Engineer", "required_skills": ["autocad", "manufacturing", "matlab"], "preferred_skills": ["solidworks", "supply chain", "python"], "keywords": ["manufacturing", "production", "process", "mechanical", "quality"]},

    # Sales
    "Sales Executive": {"category": "Sales", "required_skills": ["sales", "negotiation", "crm", "communication"], "preferred_skills": ["salesforce", "b2b", "b2c", "excel"], "keywords": ["sales", "target", "revenue", "customer", "deal"]},
    "Sales Manager": {"category": "Sales", "required_skills": ["sales", "leadership", "crm", "negotiation"], "preferred_skills": ["salesforce", "b2b", "excel", "communication"], "keywords": ["sales", "manager", "team", "target", "pipeline"]},

    # Operations Manager
    "Operations Manager": {"category": "Operations Manager", "required_skills": ["operations", "project management", "leadership", "erp"], "preferred_skills": ["supply chain", "sql", "excel", "tableau"], "keywords": ["operations", "process", "management", "efficiency", "kpi"]},
    "Supply Chain Manager": {"category": "Operations Manager", "required_skills": ["supply chain", "logistics", "operations", "excel"], "preferred_skills": ["erp", "sql", "leadership", "tableau"], "keywords": ["supply chain", "logistics", "procurement", "inventory", "operations"]},

    # ETL Developer
    "ETL Developer": {"category": "ETL Developer", "required_skills": ["etl", "sql", "informatica", "data warehousing"], "preferred_skills": ["ssis", "python", "oracle", "tableau"], "keywords": ["etl", "data pipeline", "extraction", "transformation", "warehouse"]},
    "Data Integration Engineer": {"category": "ETL Developer", "required_skills": ["etl", "sql", "datastage", "ssis"], "preferred_skills": ["python", "java", "hadoop", "kafka"], "keywords": ["data integration", "etl", "pipeline", "migration", "transformation"]},

    # Blockchain
    "Blockchain Developer": {"category": "Blockchain", "required_skills": ["blockchain", "solidity", "ethereum", "smart contracts"], "preferred_skills": ["python", "javascript", "web3", "node.js"], "keywords": ["blockchain", "smart contract", "ethereum", "decentralized", "crypto"]},
    "Web3 Developer": {"category": "Blockchain", "required_skills": ["blockchain", "web3", "ethereum", "javascript"], "preferred_skills": ["solidity", "node.js", "defi", "nft"], "keywords": ["web3", "defi", "nft", "crypto", "decentralized", "blockchain"]},

    # Arts
    "Creative Artist": {"category": "Arts", "required_skills": ["photoshop", "illustrator", "content writing"], "preferred_skills": ["after effects", "social media", "video editing"], "keywords": ["art", "creative", "visual", "painting", "gallery", "photography"]},
    "Film/Media Producer": {"category": "Arts", "required_skills": ["video editing", "photoshop", "after effects"], "preferred_skills": ["premiere pro", "content writing", "social media"], "keywords": ["film", "media", "production", "creative", "music", "video"]},

    # Database
    "Database Administrator": {"category": "Database", "required_skills": ["sql", "mysql", "postgresql", "oracle"], "preferred_skills": ["mongodb", "linux", "aws", "python"], "keywords": ["database", "dba", "query", "backup", "performance", "schema"]},
    "Database Developer": {"category": "Database", "required_skills": ["sql", "pl/sql", "oracle", "sql server"], "preferred_skills": ["mysql", "python", "redis", "performance tuning"], "keywords": ["database", "sql", "query", "stored procedure", "indexing"]},

    # Health and fitness
    "Personal Trainer": {"category": "Health and fitness", "required_skills": ["fitness", "personal training", "nutrition"], "preferred_skills": ["wellness", "communication", "yoga"], "keywords": ["trainer", "fitness", "workout", "exercise", "gym"]},
    "Fitness Coach": {"category": "Health and fitness", "required_skills": ["fitness", "wellness", "physical therapy"], "preferred_skills": ["nutrition", "communication", "yoga"], "keywords": ["coach", "fitness", "athlete", "strength", "cardio", "wellness"]},

    # Electrical Engineering
    "Electrical Engineer": {"category": "Electrical Engineering", "required_skills": ["circuit design", "embedded systems", "matlab", "autocad"], "preferred_skills": ["python", "c++", "plc", "verilog"], "keywords": ["electrical", "circuit", "embedded", "power", "electronics", "pcb"]},
    "Embedded Systems Engineer": {"category": "Electrical Engineering", "required_skills": ["embedded systems", "circuit design", "c++", "matlab"], "preferred_skills": ["plc", "scada", "python", "vhdl"], "keywords": ["embedded", "firmware", "microcontroller", "rtos", "hardware"]},

    # PMO
    "Project Manager": {"category": "PMO", "required_skills": ["project management", "agile", "scrum", "ms project"], "preferred_skills": ["pmp", "excel", "leadership", "risk management"], "keywords": ["project", "management", "delivery", "scheduling", "stakeholder"]},
    "Program Manager": {"category": "PMO", "required_skills": ["project management", "pmp", "prince2", "leadership"], "preferred_skills": ["agile", "excel", "communication", "ms project"], "keywords": ["program", "portfolio", "governance", "pmo", "milestone", "delivery"]},

    # Business Analyst
    "Business Analyst": {"category": "Business Analyst", "required_skills": ["requirements gathering", "business analysis", "sql", "excel"], "preferred_skills": ["tableau", "jira", "agile", "power bi"], "keywords": ["business analyst", "requirements", "analysis", "process", "stakeholder"]},
    "Product Analyst": {"category": "Business Analyst", "required_skills": ["business analysis", "sql", "tableau", "excel"], "preferred_skills": ["python", "jira", "agile", "bpmn"], "keywords": ["product", "analysis", "metrics", "kpi", "stakeholder", "requirements"]},

    # DotNet Developer
    ".NET Developer": {"category": "DotNet Developer", "required_skills": ["c#", ".net", "asp.net", "sql"], "preferred_skills": ["azure", "javascript", "react", "git"], "keywords": ["dotnet", ".net", "c#", "developer", "backend", "asp.net"]},
    "Full Stack .NET Developer": {"category": "DotNet Developer", "required_skills": ["c#", ".net", "asp.net", "mvc", "sql"], "preferred_skills": ["react", "angular", "azure", "entity framework"], "keywords": [".net", "full stack", "c#", "mvc", "web api", "microsoft"]},

    # Automation Testing
    "Automation Test Engineer": {"category": "Automation Testing", "required_skills": ["selenium", "appium", "python", "test automation"], "preferred_skills": ["cypress", "jenkins", "java", "api testing"], "keywords": ["automation", "testing", "selenium", "scripts", "qa automation"]},
    "SDET (Software Development Engineer in Test)": {"category": "Automation Testing", "required_skills": ["selenium", "python", "cypress", "playwright"], "preferred_skills": ["javascript", "jenkins", "git", "api testing"], "keywords": ["sdet", "automation", "framework", "continuous testing", "regression"]},

    # Network Security Engineer
    "Cybersecurity Analyst": {"category": "Network Security Engineer", "required_skills": ["cybersecurity", "networking", "siem", "linux"], "preferred_skills": ["python", "firewall", "ethical hacking", "bash"], "keywords": ["security", "cybersecurity", "threat", "vulnerability", "soc"]},
    "Penetration Tester": {"category": "Network Security Engineer", "required_skills": ["penetration testing", "cybersecurity", "networking", "linux"], "preferred_skills": ["python", "bash", "ethical hacking", "encryption"], "keywords": ["penetration testing", "ethical hacking", "security", "vulnerability", "exploit"]},
    "Network Security Engineer": {"category": "Network Security Engineer", "required_skills": ["networking", "firewall", "cybersecurity", "cisco"], "preferred_skills": ["python", "linux", "vpn", "siem"], "keywords": ["network", "security", "firewall", "routing", "incident response"]},

    # Civil Engineer
    "Civil Engineer": {"category": "Civil Engineer", "required_skills": ["autocad", "construction", "site management", "structural design"], "preferred_skills": ["project management", "excel", "staad pro", "revit"], "keywords": ["civil", "structural", "construction", "infrastructure", "site"]},
    "Structural Engineer": {"category": "Civil Engineer", "required_skills": ["autocad", "staad pro", "structural design", "construction"], "preferred_skills": ["revit", "excel", "project management"], "keywords": ["structural", "bridge", "foundation", "concrete", "design", "civil"]},

    # SAP Developer
    "SAP ABAP Developer": {"category": "SAP Developer", "required_skills": ["sap", "abap", "bapi", "sap s/4hana"], "preferred_skills": ["idoc", "sql", "java", "erp"], "keywords": ["sap", "abap", "erp", "customization", "integration", "bapi"]},
    "SAP Functional Consultant": {"category": "SAP Developer", "required_skills": ["sap", "sap mm", "sap fi", "sap sd"], "preferred_skills": ["abap", "erp", "sql", "configuration"], "keywords": ["sap", "functional", "module", "consultant", "configuration", "implementation"]},

    # Advocate
    "Legal Advisor": {"category": "Advocate", "required_skills": ["legal", "litigation", "contract", "law"], "preferred_skills": ["compliance", "negotiation", "drafting"], "keywords": ["legal", "law", "court", "case", "counsel", "advocate"]},
    "Corporate Lawyer": {"category": "Advocate", "required_skills": ["legal", "contract", "compliance", "law"], "preferred_skills": ["litigation", "negotiation", "advocacy"], "keywords": ["corporate", "contract", "mergers", "legal", "compliance", "attorney"]},
}

# ============================================================================
# Preprocessing
# ============================================================================

def preprocess_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def remove_gender_words(text: str) -> str:
    words = text.split()
    all_gender_words = GENDER_WORDS['male'] + GENDER_WORDS['female']
    return ' '.join('[PERSON]' if w.lower() in all_gender_words else w for w in words)


def extract_skills(text: str) -> list:
    text_lower = text.lower()
    found = []
    for skill in SKILLS_DATABASE:
        if skill in text_lower:
            found.append(skill.title() if len(skill) > 3 else skill.upper())
    return sorted(set(found))


def extract_text_from_pdf(pdf_file) -> str:
    pdf_bytes = pdf_file.read()

    # 1. Try PyMuPDF (fitz) — most robust, handles copy-protected PDFs
    if PYMUPDF_SUPPORT:
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
            if text.strip():
                return text.strip()
        except Exception:
            pass

    # 2. Try pdfplumber — better layout handling than PyPDF2
    if PDFPLUMBER_SUPPORT:
        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            if text.strip():
                return text.strip()
        except Exception:
            pass

    # 3. Fall back to PyPDF2
    if PDF_SUPPORT:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            text = " ".join(page.extract_text() or "" for page in reader.pages).strip()
            if text.strip():
                return text.strip()
        except Exception:
            pass

    # 4. OCR fallback — for scanned / image-based PDFs
    if OCR_SUPPORT:
        def _ensure_tesseract_available() -> bool:
            try:
                _ = pytesseract.get_tesseract_version()
                return True
            except Exception:
                # Common Windows install location
                candidates = [
                    r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
                    r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe",
                ]
                for p in candidates:
                    if os.path.exists(p):
                        try:
                            pytesseract.pytesseract.tesseract_cmd = p
                            _ = pytesseract.get_tesseract_version()
                            return True
                        except Exception:
                            pass

            st.warning("OCR is available, but the Tesseract engine wasn't found. Install Tesseract OCR (and ensure it's on PATH), then retry.")
            return False

        if _ensure_tesseract_available():
            try:
                st.info("📸 Text layer not found — running OCR on scanned PDF (this may take a moment)...")

                ocr_chunks = []
                # Prefer PyMuPDF rasterization (avoids Poppler dependency on Windows)
                if PYMUPDF_SUPPORT:
                    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                    zoom = 200 / 72  # 200 DPI
                    mat = pymupdf.Matrix(zoom, zoom)
                    for page in doc:
                        pix = page.get_pixmap(matrix=mat, alpha=False)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_chunks.append(pytesseract.image_to_string(img, config="--oem 3 --psm 6"))
                    doc.close()
                elif PDF2IMAGE_SUPPORT:
                    images = convert_from_bytes(pdf_bytes, dpi=200)
                    ocr_chunks = [pytesseract.image_to_string(img, config="--oem 3 --psm 6") for img in images]
                else:
                    st.warning("OCR can't run because no PDF-to-image renderer is installed.")

                ocr_text = "\n".join(ocr_chunks).strip()
                if ocr_text:
                    return ocr_text
            except Exception as e:
                st.error(f"OCR error: {e}")

    return ""


# ============================================================================
# Skill-based Category Prediction
# ============================================================================

def predict_category_by_skills(text: str) -> tuple:
    text_lower = text.lower()
    scores, matched = {}, {}
    for category, groups in CATEGORY_SKILLS.items():
        score, matches = 0, []
        for skill in groups['primary']:
            if skill in text_lower:
                score += 3; matches.append(skill)
        for skill in groups['secondary']:
            if skill in text_lower:
                score += 1; matches.append(skill)
        for kw in groups['keywords']:
            if kw in text_lower:
                score += 2; matches.append(kw)
        scores[category] = score
        matched[category] = matches
    predicted = max(scores, key=scores.get) if max(scores.values()) > 0 else "Unknown"
    return predicted, scores, matched


def job_fit_score(resume_text: str, job_name: str) -> dict:
    job = JOB_LISTINGS[job_name]
    text_lower = resume_text.lower()

    req_matched = [s for s in job["required_skills"] if s in text_lower]
    pref_matched = [s for s in job["preferred_skills"] if s in text_lower]
    kw_matched = [k for k in job["keywords"] if k in text_lower]

    req_total = max(len(job["required_skills"]), 1)
    pref_total = max(len(job["preferred_skills"]), 1)
    kw_total = max(len(job["keywords"]), 1)

    score = (len(req_matched)/req_total)*50 + (len(pref_matched)/pref_total)*30 + (len(kw_matched)/kw_total)*20
    score = round(score, 1)

    if score >= 60:
        verdict, color, detail = "SELECTED", "#16a34a", "Strong match — candidate meets core requirements."
    elif score >= 35:
        verdict, color, detail = "MAYBE", "#d97706", "Partial match — some gaps remain."
    else:
        verdict, color, detail = "NOT SELECTED", "#dc2626", "Weak match — candidate does not meet minimum requirements."

    return {
        "score": score, "verdict": verdict, "color": color, "detail": detail,
        "req_matched": req_matched,
        "req_missing": [s for s in job["required_skills"] if s not in text_lower],
        "pref_matched": pref_matched, "kw_matched": kw_matched,
        "job_category": job["category"]
    }


# ============================================================================
# ML Model
# ============================================================================

class ResumeScreeningModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=1000, random_state=42, C=5)
        self.is_trained = False
        self.metrics = {}

    def train(self, X: list, y: list) -> dict:
        X_proc = [preprocess_text(t) for t in X]

        # 5-fold stratified cross-validation for honest, reliable metrics
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
            ('lr', LogisticRegression(max_iter=1000, random_state=42, C=5))
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_results = cross_validate(
            pipeline, X_proc, y, cv=cv,
            scoring=['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        )
        self.metrics = {
            'accuracy':  cv_results['test_accuracy'].mean(),
            'accuracy_std':  cv_results['test_accuracy'].std(),
            'precision': cv_results['test_precision_weighted'].mean(),
            'precision_std': cv_results['test_precision_weighted'].std(),
            'recall':    cv_results['test_recall_weighted'].mean(),
            'recall_std':    cv_results['test_recall_weighted'].std(),
            'f1':        cv_results['test_f1_weighted'].mean(),
            'f1_std':        cv_results['test_f1_weighted'].std(),
        }

        # Train final model on ALL data for best prediction quality
        X_vec = self.vectorizer.fit_transform(X_proc)
        self.model.fit(X_vec, y)
        self.is_trained = True
        return self.metrics

    def predict(self, text: str) -> str:
        proc = preprocess_text(text)
        return self.model.predict(self.vectorizer.transform([proc]))[0]

    def predict_proba(self, text: str) -> dict:
        proc = preprocess_text(text)
        probs = self.model.predict_proba(self.vectorizer.transform([proc]))[0]
        return dict(zip(self.model.classes_, probs))

    def get_top_features(self, text: str, n: int = 5) -> list:
        proc = preprocess_text(text)
        vec = self.vectorizer.transform([proc])
        names = self.vectorizer.get_feature_names_out()
        tfidf = vec.toarray()[0]
        pred = self.model.predict(vec)[0]
        idx = list(self.model.classes_).index(pred)
        coef = self.model.coef_[0] if len(self.model.classes_) == 2 else self.model.coef_[idx]
        importance = tfidf * coef
        nonzero = np.where(tfidf > 0)[0]
        if len(nonzero) == 0:
            return []
        top = nonzero[np.argsort(np.abs(importance[nonzero]))[-n:]][::-1]
        return [(names[i], float(importance[i])) for i in top]


def explain_with_shap(resume_model: "ResumeScreeningModel", df: pd.DataFrame, text: str, top_n: int = 10) -> pd.DataFrame | None:
    if not SHAP_SUPPORT:
        return None

    proc = preprocess_text(text)
    X = resume_model.vectorizer.transform([proc])
    feature_names = resume_model.vectorizer.get_feature_names_out()

    # Small background sample for SHAP (kept small for speed)
    bg_texts = df["resume_text"].astype(str).sample(n=min(100, len(df)), random_state=42).tolist()
    bg_proc = [preprocess_text(t) for t in bg_texts]
    bg_X = resume_model.vectorizer.transform(bg_proc)

    pred_label = resume_model.model.predict(X)[0]
    pred_idx = list(resume_model.model.classes_).index(pred_label)

    try:
        explainer = shap.Explainer(resume_model.model, bg_X, feature_names=feature_names)
        sv = explainer(X)
    except Exception:
        # Fallback for environments where shap.Explainer cannot infer a suitable explainer
        explainer = shap.LinearExplainer(resume_model.model, bg_X)
        sv = explainer(X)

    values = sv.values
    if isinstance(values, list):
        # Some SHAP versions return a list (one array per class)
        shap_vals = np.asarray(values[pred_idx])[0]
    else:
        values = np.asarray(values)
        if values.ndim == 3:
            shap_vals = values[0, :, pred_idx]
        elif values.ndim == 2:
            shap_vals = values[0]
        else:
            shap_vals = values.reshape(-1)

    x_row = X.toarray()[0]
    nonzero = np.where(x_row > 0)[0]
    if len(nonzero) == 0:
        return pd.DataFrame(columns=["feature", "shap_value"])

    top_idx = nonzero[np.argsort(np.abs(shap_vals[nonzero]))[-top_n:]][::-1]
    out = pd.DataFrame({
        "feature": feature_names[top_idx],
        "shap_value": shap_vals[top_idx],
    })
    out["direction"] = np.where(out["shap_value"] >= 0, "pushes toward prediction", "pushes away")
    return out


# ============================================================================
# Bias Detection & Fairness
# ============================================================================

def detect_bias(text: str) -> dict:
    words = text.lower().split()
    male = [w for w in words if w in GENDER_WORDS['male']]
    female = [w for w in words if w in GENDER_WORDS['female']]
    return {'has_bias': bool(male or female), 'male_words': list(set(male)),
            'female_words': list(set(female)), 'total_bias_words': len(male)+len(female)}


def fairness_check(model, text: str) -> dict:
    orig = model.predict(text)
    neutral = model.predict(remove_gender_words(text))
    return {'original': orig, 'neutralized': neutral,
            'is_fair': orig == neutral, 'changed': orig != neutral}


# ============================================================================
# Data Loading — from real CSV
# ============================================================================

@st.cache_resource
def load_and_train_model():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=['resume_text', 'category'])
    df['resume_text'] = df['resume_text'].astype(str)
    df['category'] = df['category'].astype(str).str.strip()
    model = ResumeScreeningModel()
    model.train(df['resume_text'].tolist(), df['category'].tolist())
    return model, df


# ============================================================================
# UI
# ============================================================================

def inject_css(dark_mode: bool):
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* ── Global font ── */
    html, body, [class*="css"],
    .stApp, .stMarkdown, .stTextInput, .stSelectbox,
    button, label, p, span, div { font-family: 'Inter', sans-serif !important; }

    /*
      Streamlit uses Material Icons/Symbols as *ligature text* (e.g. "upload", "arrow_right").
      The global font override above can break icons and make that text visible.
    */
    .material-icons,
    .material-icons-outlined,
    .material-icons-round,
    .material-icons-sharp,
    .material-icons-two-tone {
        font-family: 'Material Icons' !important;
    }
    .material-symbols-outlined { font-family: 'Material Symbols Outlined' !important; }
    .material-symbols-rounded  { font-family: 'Material Symbols Rounded' !important; }
    .material-symbols-sharp    { font-family: 'Material Symbols Sharp' !important; }
    [data-testid="stIconMaterial"] {
        font-family: 'Material Symbols Rounded' !important;
        font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 20;
    }

    /* ── Page background ── */
    .stApp { background: #f0f4f8 !important; }
    .main .block-container { padding-top: 1.5rem; }

    /* ── Force all main-area text dark so cards are always readable ── */
    .stApp .stMarkdown p,
    .stApp .stMarkdown li,
    .stApp .stMarkdown strong,
    .stApp .stMarkdown em,
    .stApp label,
    .stApp .stCaption { color: #1e293b !important; }

    /* ── Preformatted/text outputs (light mode) ── */
    [data-testid="stText"] pre,
    [data-testid="stText"] code,
    [data-testid="stTextArea"] textarea {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        opacity: 1 !important;
    }
    [data-testid="stText"] pre,
    [data-testid="stText"] pre * {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        opacity: 1 !important;
    }
    [data-testid="stText"] pre {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
    }
    [data-testid="stTextArea"] textarea {
        background: #ffffff !important;
        border-color: #e2e8f0 !important;
    }

    /* ── Sidebar — dark navy ── */
    [data-testid="stSidebar"] > div:first-child {
        background: #0f172a !important;
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown div,
    [data-testid="stSidebar"] .stMarkdown span,
    [data-testid="stSidebar"] .stMarkdown strong,
    [data-testid="stSidebar"] .stMarkdown li { color: #94a3b8 !important; }
    [data-testid="stSidebar"] label { color: #94a3b8 !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #f1f5f9 !important; }
    [data-testid="stSidebar"] hr { border-color: #1e293b !important; }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] p { color: #64748b !important; font-size: 11px !important; }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #e2e8f0 !important; font-size: 18px !important; }
    [data-testid="stSidebar"] [data-testid="stMetricDelta"] { color: #64748b !important; font-size: 11px !important; }

    /* ── Page hero banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #1d4ed8 100%);
        border-radius: 16px;
        padding: 36px 40px;
        margin-bottom: 28px;
        color: white;
        overflow: hidden;
    }
    .hero-brand { display: flex; align-items: center; gap: 16px; }
    .logo-badge { width: 44px; height: 44px; flex: 0 0 auto; }

    /* Image logo support (uses a local logo file if present) */
    .logo-img-mark {
        width: 44px;
        height: 44px;
        flex: 0 0 auto;
        object-fit: cover;
        object-position: left center;
        border-radius: 12px;
        background: rgba(255,255,255,.92);
    }
    .logo-img-full {
        height: 36px;
        width: auto;
        max-width: 220px;
        object-fit: contain;
    }

    .hero-text { flex: 1 1 auto; }
    .hero-banner h1 { margin: 0 0 6px; font-size: 2rem; font-weight: 700; color: white !important; }
    /* Override the global "main text is dark" rule for the hero subtitle */
    .stApp .stMarkdown .hero-banner p { margin: 0; font-size: 1rem; color: #dbeafe !important; opacity: .95; text-shadow: 0 1px 1px rgba(0,0,0,.25); }

    /* ── Sidebar brand ── */
    .sidebar-brand { display: flex; align-items: center; gap: 12px; margin: 6px 0 10px; }
    .sidebar-brand-title { font-size: 1.05rem; font-weight: 700; color: #f1f5f9; line-height: 1.2; }

    /* ── Native Streamlit containers styled as cards ── */
    [data-testid="stContainer"] {
        background: white !important;
        border-radius: 12px !important;
        padding: 20px 24px !important;
        margin-bottom: 16px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,.07), 0 4px 16px rgba(0,0,0,.04) !important;
    }
    [data-testid="stContainer"] p,
    [data-testid="stContainer"] li,
    [data-testid="stContainer"] label,
    [data-testid="stContainer"] span:not([class*="pill"]) { color: #1e293b !important; }

    .section-title {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .08em;
        color: #64748b;
        margin: 0 0 14px;
    }

    /* ── Step badge ── */
    .step-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: .05em;
        padding: 4px 12px;
        border-radius: 20px;
        margin-bottom: 10px;
    }

    /* ── Verdict banner ── */
    .verdict-banner {
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 24px;
        display: flex;
        align-items: flex-start;
        gap: 20px;
    }
    .verdict-icon { font-size: 2.8rem; line-height: 1; }
    .verdict-label { font-size: 1.7rem; font-weight: 700; margin: 0 0 4px; }
    .verdict-detail { font-size: 0.95rem; margin: 0 0 8px; opacity: .85; }
    .verdict-meta { font-size: 0.82rem; opacity: .7; }

    /* ── Score ring ── */
    .score-ring-wrap { text-align: center; padding: 12px 0; }
    .score-ring-num { font-size: 3rem; font-weight: 700; line-height: 1; }
    .score-ring-label { font-size: 0.75rem; color: #64748b; margin-top: 4px; letter-spacing: .05em; }

    /* ── Skill pills ── */
    .pill-blue {
        display: inline-block; background: #1d4ed8; color: white;
        padding: 3px 12px; border-radius: 20px; font-size: 12px;
        font-weight: 500; margin: 2px;
    }
    .pill-green {
        display: inline-block; background: #059669; color: white;
        padding: 3px 12px; border-radius: 20px; font-size: 12px;
        font-weight: 500; margin: 2px;
    }
    .pill-red {
        display: inline-block; background: #fee2e2; color: #dc2626;
        padding: 3px 12px; border-radius: 20px; font-size: 12px;
        font-weight: 500; margin: 2px; border: 1px solid #fca5a5;
    }
    .pill-amber {
        display: inline-block; background: #fffbeb; color: #d97706;
        padding: 3px 12px; border-radius: 20px; font-size: 12px;
        font-weight: 500; margin: 2px; border: 1px solid #fcd34d;
    }
    .pill-slate {
        display: inline-block; background: #f1f5f9; color: #475569;
        padding: 3px 12px; border-radius: 20px; font-size: 12px;
        font-weight: 500; margin: 2px; border: 1px solid #e2e8f0;
    }

    /* ── Row label helper ── */
    .row-label {
        font-size: 0.72rem; font-weight: 600; letter-spacing: .06em;
        text-transform: uppercase; color: #94a3b8; margin: 14px 0 6px;
    }

    /* ── Divider ── */
    .slim-divider { border: none; border-top: 1px solid #e2e8f0; margin: 18px 0; }

    /* ── Progress bar override ── */
    .stProgress > div > div { border-radius: 8px; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px; background: #f1f5f9; padding: 4px; border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px; font-weight: 500; font-size: 14px;
        color: #64748b; padding: 6px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: white !important; color: #1d4ed8 !important;
        box-shadow: 0 1px 4px rgba(0,0,0,.1);
    }

    /* ── Buttons ── */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        border: none; border-radius: 10px; font-weight: 600;
        font-size: 15px; padding: 12px 24px;
        box-shadow: 0 2px 8px rgba(37,99,235,.35);
        transition: all .2s;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(37,99,235,.45);
    }

    /* ── Selectbox ── */
    .stSelectbox > div > div { border-radius: 8px; border-color: #e2e8f0; }
    /* Force light-mode widget colors (prevents dark leftover styles after toggling) */
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: #ffffff !important;
        border-color: #e2e8f0 !important;
    }
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSelectbox"] [role="combobox"] *,
    [data-testid="stSelectbox"] input { color: #0f172a !important; }
    [data-testid="stSelectbox"] svg { color: #64748b !important; fill: #64748b !important; }

    /* Select dropdown popover (light mode) */
    div[data-baseweb="popover"] {
        background: #ffffff !important;
    }
    div[data-baseweb="popover"] ul[role="listbox"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
    }
    div[data-baseweb="popover"] ul[role="listbox"] li {
        color: #0f172a !important;
    }

    /* ── Expander headers (light mode) ── */
    [data-testid="stExpander"] summary {
        background: #f8fafc !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * { color: #1e293b !important; }
    [data-testid="stExpander"] svg { color: #64748b !important; fill: #64748b !important; }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        border: 2px dashed #cbd5e1; border-radius: 12px;
        background: #f8fafc;
    }
    [data-testid="stFileUploader"]:hover { border-color: #2563eb; background: #eff6ff; }
    [data-testid="stFileUploaderDropzone"] {
        background: #f8fafc !important;
        color: #1e293b !important;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #1e293b !important; }
    [data-testid="stFileUploaderDropzone"] button {
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }
    /* Uploaded file row (filename/size) */
    [data-testid="stFileUploader"] { color: #1e293b !important; }
    [data-testid="stFileUploader"] * { color: #1e293b !important; }
    [data-testid="stFileUploader"] small { color: #64748b !important; }
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] button * { color: #0f172a !important; }
    [data-testid="stFileUploader"] svg { color: #64748b !important; fill: #64748b !important; }

    /* ── Charts / tables (light mode) ── */
    [data-testid="stDataFrame"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
    [data-testid="stDataFrame"] * { color: #0f172a !important; }

    /* ── Metrics ── */
    .stat-card {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 14px 18px; text-align: center;
    }
    .stat-card-value { font-size: 1.8rem; font-weight: 700; color: #0f172a; }
    .stat-card-label { font-size: 0.7rem; color: #64748b; font-weight: 600;
                       text-transform: uppercase; letter-spacing: .06em; margin-top: 2px; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
    </style>
    """, unsafe_allow_html=True)

    if dark_mode:
        st.markdown("""
        <style>
        /* ── Dark mode overrides ── */
        .stApp { background: #0b1220 !important; }

        /* Make all main content readable in dark mode */
        .stApp .stMarkdown p,
        .stApp .stMarkdown li,
        .stApp .stMarkdown strong,
        .stApp .stMarkdown em,
        .stApp label,
        .stApp .stCaption { color: #e2e8f0 !important; }

        /* Preformatted/text outputs (dark mode) */
        [data-testid="stText"] pre,
        [data-testid="stText"] code,
        [data-testid="stTextArea"] textarea {
            color: #e2e8f0 !important;
            -webkit-text-fill-color: #e2e8f0 !important;
            opacity: 1 !important;
        }
        [data-testid="stText"] pre,
        [data-testid="stText"] pre * {
            color: #e2e8f0 !important;
            -webkit-text-fill-color: #e2e8f0 !important;
            opacity: 1 !important;
        }
        [data-testid="stText"] pre {
            background: #0b1220 !important;
            border: 1px solid #1e293b !important;
        }
        [data-testid="stTextArea"] textarea {
            background: #0b1220 !important;
            border-color: #334155 !important;
        }

        [data-testid="stContainer"] { background: #0f172a !important; box-shadow: 0 1px 3px rgba(0,0,0,.35), 0 8px 24px rgba(0,0,0,.22) !important; }
        [data-testid="stContainer"] p,
        [data-testid="stContainer"] li,
        [data-testid="stContainer"] label,
        [data-testid="stContainer"] span:not([class*="pill"]) { color: #e2e8f0 !important; }

        .section-title { color: #94a3b8 !important; }
        .row-label { color: #94a3b8 !important; }
        .slim-divider { border-top-color: #1e293b !important; }

        .stTabs [data-baseweb="tab-list"] { background: #0b1220 !important; }
        .stTabs [data-baseweb="tab"] { color: #94a3b8 !important; }
        .stTabs [aria-selected="true"] { background: #0f172a !important; color: #93c5fd !important; }

        .stSelectbox > div > div { border-color: #334155 !important; background: #0b1220 !important; }
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stSelectbox"] [role="combobox"] *,
        [data-testid="stSelectbox"] input { color: #e2e8f0 !important; }

        /* Expander headers */
        [data-testid="stExpander"] summary {
            background: #0b1220 !important;
            border: 1px solid #1e293b !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * { color: #e2e8f0 !important; }
        [data-testid="stExpander"] svg { color: #94a3b8 !important; fill: #94a3b8 !important; }

        [data-testid="stFileUploader"] { background: #0b1220 !important; border-color: #334155 !important; }
        [data-testid="stFileUploader"]:hover { border-color: #2563eb !important; background: #0f172a !important; }
        [data-testid="stFileUploaderDropzone"] { background: #0b1220 !important; }
        [data-testid="stFileUploaderDropzone"] * { color: #e2e8f0 !important; }
        [data-testid="stFileUploaderDropzone"] button {
            background: #0f172a !important;
            color: #e2e8f0 !important;
            border: 1px solid #334155 !important;
        }

        .stat-card { background: #0b1220 !important; border-color: #1e293b !important; }
        .stat-card-value { color: #e2e8f0 !important; }
        .stat-card-label { color: #94a3b8 !important; }

        ::-webkit-scrollbar-thumb { background: #334155; }
        </style>
        """, unsafe_allow_html=True)


def _find_logo_path() -> str | None:
    base_dir = os.path.dirname(__file__)
    for name in ("logo.png", "logo.jpg", "logo.jpeg", "logo.webp"):
        path = os.path.join(base_dir, name)
        if os.path.exists(path):
            return path
    return None


@st.cache_data
def _logo_data_uri(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".png":
        mime = "image/png"
    elif ext in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    elif ext == ".webp":
        mime = "image/webp"
    else:
        mime = "application/octet-stream"

    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")

    return f"data:{mime};base64,{encoded}"


def render_section_header(label: str):
    st.markdown(f'<p class="section-title">{label}</p>', unsafe_allow_html=True)


def render_step_badge(n: int, label: str):
    st.markdown(f'<div class="step-badge">STEP {n} &nbsp;·&nbsp; {label}</div>', unsafe_allow_html=True)


def render_pill(text: str, kind: str = "blue") -> str:
    return f'<span class="pill-{kind}">{text}</span>'


def main():
    dark_mode = bool(st.session_state.get("dark_mode", False))
    inject_css(dark_mode)

    compute_shap = False

    logo_path = _find_logo_path()

    hero_logo_html = """
    <svg class="logo-badge" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Logo">
        <defs>
            <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#2563eb"/>
                <stop offset="1" stop-color="#0ea5e9"/>
            </linearGradient>
        </defs>
        <rect x="6" y="6" width="52" height="52" rx="14" fill="url(#g)" />
        <text x="32" y="39" text-anchor="middle" font-size="22" font-weight="700" fill="#ffffff" font-family="Inter, Arial, sans-serif">ZS</text>
    </svg>
    """.strip()

    sidebar_logo_html = """
    <svg class="logo-badge" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Logo">
        <defs>
            <linearGradient id="gs" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#2563eb"/>
                <stop offset="1" stop-color="#0ea5e9"/>
            </linearGradient>
        </defs>
        <rect x="6" y="6" width="52" height="52" rx="14" fill="url(#gs)" />
        <text x="32" y="39" text-anchor="middle" font-size="22" font-weight="700" fill="#ffffff" font-family="Inter, Arial, sans-serif">ZS</text>
    </svg>
    """.strip()

    sidebar_title_html = '<div class="sidebar-brand-title">Resume Screener</div>'

    if logo_path:
        uri = _logo_data_uri(logo_path)
        hero_logo_html = f'<img class="logo-img-mark" src="{uri}" alt="Resume Screening Logo" />'
        sidebar_logo_html = f'<img class="logo-img-full" src="{uri}" alt="Resume Screening Logo" />'
        sidebar_title_html = ""

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-brand">
            {hero_logo_html}
            <div class="hero-text">
                <h1>AI Resume Screening System</h1>
                <p>Intelligent candidate evaluation &nbsp;·&nbsp; Responsible AI &nbsp;·&nbsp; Bias detection &nbsp;·&nbsp; 25 job categories</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div class="sidebar-brand">
            {sidebar_logo_html}
            {sidebar_title_html}
        </div>
        """, unsafe_allow_html=True)
        st.toggle("Dark mode", key="dark_mode", value=dark_mode)
        st.divider()
        st.markdown(
            '<p style="font-size:13px;line-height:1.7;color:#94a3b8;">'
            'Upload a PDF or paste a resume, select a target job role, then click '
            '<b style="color:#e2e8f0;">Analyze &amp; Screen Candidate</b> to get an instant verdict.</p>',
            unsafe_allow_html=True
        )
        st.divider()
        st.markdown('<p style="font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin-bottom:6px;">Features</p>', unsafe_allow_html=True)
        for feat in ["PDF Upload & OCR", "Job Fit Scoring", "Skill Extraction",
                     "Bias Detection", "Fairness Check", "25 Job Categories"]:
            st.markdown(f'<p style="font-size:13px;margin:3px 0;color:#94a3b8;">· {feat}</p>', unsafe_allow_html=True)

        st.divider()
        st.markdown('<p style="font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin-bottom:6px;">Explainability</p>', unsafe_allow_html=True)

        if not SHAP_SUPPORT:
            st.caption("SHAP not installed. Install with: `python -m pip install shap`")
        compute_shap = st.checkbox("Compute SHAP explanation (slow)", value=False, disabled=not SHAP_SUPPORT)

    # ── Model (load once, cached) ──────────────────────────────────────────────
    with st.spinner("Training model on 1,129 resumes (5-fold cross-validation)..."):
        model, df = load_and_train_model()

    with st.sidebar:
        st.divider()
        st.markdown('<p style="font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin-bottom:2px;">Model Performance</p>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:11px;color:#64748b;margin:0 0 8px;">5-fold CV &nbsp;·&nbsp; {len(df):,} resumes &nbsp;·&nbsp; {df["category"].nunique()} categories</p>', unsafe_allow_html=True)
        m = model.metrics
        st.markdown(f"""
        <table style="width:100%;border-collapse:collapse;font-size:13px;">
          <tr>
            <td style="color:#94a3b8;padding:4px 0;">Accuracy</td>
            <td style="color:#e2e8f0;font-weight:600;text-align:right;">{m['accuracy']:.1%} <span style="color:#475569;font-size:11px;">±{m['accuracy_std']:.1%}</span></td>
          </tr>
          <tr>
            <td style="color:#94a3b8;padding:4px 0;">Precision</td>
            <td style="color:#e2e8f0;font-weight:600;text-align:right;">{m['precision']:.1%} <span style="color:#475569;font-size:11px;">±{m['precision_std']:.1%}</span></td>
          </tr>
          <tr>
            <td style="color:#94a3b8;padding:4px 0;">Recall</td>
            <td style="color:#e2e8f0;font-weight:600;text-align:right;">{m['recall']:.1%} <span style="color:#475569;font-size:11px;">±{m['recall_std']:.1%}</span></td>
          </tr>
          <tr>
            <td style="color:#94a3b8;padding:4px 0;">F1 Score</td>
            <td style="color:#e2e8f0;font-weight:600;text-align:right;">{m['f1']:.1%} <span style="color:#475569;font-size:11px;">±{m['f1_std']:.1%}</span></td>
          </tr>
        </table>
        """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — Resume Input
    # ══════════════════════════════════════════════════════════════════════════
    with st.container(border=True):
        render_step_badge(1, "UPLOAD OR ENTER RESUME")
        tab1, tab2 = st.tabs(["  Upload PDF  ", "  Paste Text  "])
        resume_text = ""

        with tab1:
            pdf = st.file_uploader("Upload PDF resume", type=["pdf"], label_visibility="collapsed")
            if pdf:
                with st.spinner("Extracting text…"):
                    resume_text = extract_text_from_pdf(pdf)
                if resume_text:
                    st.success(f"✅ Extracted {len(resume_text):,} characters from **{pdf.name}**")
                    with st.expander("Preview extracted text"):
                        st.text(resume_text[:2000] + ("…" if len(resume_text) > 2000 else ""))
                else:
                    st.error("Could not extract text from this PDF.")
                    if OCR_SUPPORT:
                        st.caption("If it's a scanned/image-only PDF, OCR requires the Tesseract engine (tesseract.exe) to be installed on your system.")
                    else:
                        st.caption("OCR isn't available in this Python environment (missing pytesseract/Pillow). Install OCR dependencies and retry.")

        with tab2:
            manual = st.text_area("Resume text", height=220,
                                  placeholder="Paste the full resume text here…",
                                  label_visibility="collapsed")
            if manual.strip():
                resume_text = manual

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — Job Role Selection
    # ══════════════════════════════════════════════════════════════════════════
    with st.container(border=True):
        render_step_badge(2, "SELECT A JOB ROLE")

        all_jobs = sorted(JOB_LISTINGS.keys())
        all_cats = sorted(set(v["category"] for v in JOB_LISTINGS.values()))

        col_cat, col_job = st.columns([1, 2])
        with col_cat:
            cat_filter = st.selectbox("Category", ["All Categories"] + all_cats)
        with col_job:
            filtered = [j for j in all_jobs if cat_filter == "All Categories" or JOB_LISTINGS[j]["category"] == cat_filter]
            selected_job = st.selectbox("Job Role", filtered)

        if selected_job:
            job = JOB_LISTINGS[selected_job]
            with st.expander(f"View requirements — {selected_job}"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown('<p class="row-label">Required Skills</p>', unsafe_allow_html=True)
                    pills = " ".join(render_pill(s, "blue") for s in (job["required_skills"] or ["—"]))
                    st.markdown(f'<div style="line-height:2.4">{pills}</div>', unsafe_allow_html=True)
                with c2:
                    st.markdown('<p class="row-label">Preferred Skills</p>', unsafe_allow_html=True)
                    pills = " ".join(render_pill(s, "slate") for s in (job["preferred_skills"] or ["—"]))
                    st.markdown(f'<div style="line-height:2.4">{pills}</div>', unsafe_allow_html=True)
                with c3:
                    st.markdown('<p class="row-label">Keywords</p>', unsafe_allow_html=True)
                    pills = " ".join(render_pill(k, "amber") for k in (job["keywords"] or ["—"]))
                    st.markdown(f'<div style="line-height:2.4">{pills}</div>', unsafe_allow_html=True)

    # ── Analyze Button ────────────────────────────────────────────────────────
    btn = st.button("Analyze & Screen Candidate", type="primary", use_container_width=True)

    if btn:
        if not resume_text.strip():
            st.warning("Please upload a PDF or paste resume text before analyzing.")
            st.stop()

        with st.spinner("Analyzing resume…"):
            ml_pred      = model.predict(resume_text)
            skill_pred, skill_scores, matched = predict_category_by_skills(resume_text)
            prediction   = skill_pred if skill_scores.get(skill_pred, 0) > 0 else ml_pred
            bias         = detect_bias(resume_text)
            features     = model.get_top_features(resume_text, n=5)
            fairness     = fairness_check(model, resume_text)
            skills       = extract_skills(resume_text)
            fit          = job_fit_score(resume_text, selected_job)

            shap_expl = explain_with_shap(model, df, resume_text, top_n=12) if compute_shap else None

        # ── Verdict ───────────────────────────────────────────────────────────
        verdict_cfg = {
            "SELECTED":     ("#ecfdf5", "#059669", "✅"),
            "MAYBE":        ("#fffbeb", "#d97706", "⚠️"),
            "NOT SELECTED": ("#fef2f2", "#dc2626", "❌"),
        }
        bg, accent, icon = verdict_cfg[fit["verdict"]]

        st.markdown(f"""
        <div class="verdict-banner" style="background:{bg};border:1.5px solid {accent}55;">
            <div class="verdict-icon">{icon}</div>
            <div>
                <div class="verdict-label" style="color:{accent};">{fit['verdict']}</div>
                <div class="verdict-detail" style="color:{accent};">{fit['detail']}</div>
                <div class="verdict-meta" style="color:#475569;">
                    <strong>Role:</strong> {selected_job} &nbsp;·&nbsp;
                    <strong>Category:</strong> {fit['job_category']} &nbsp;·&nbsp;
                    <strong>Fit Score:</strong> {fit['score']}/100
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Two-column detail ──────────────────────────────────────────────────
        left, right = st.columns(2, gap="medium")

        with left:
            with st.container(border=True):
                render_section_header("Job Fit Breakdown")
                score_color = "#059669" if fit['score'] >= 60 else ("#d97706" if fit['score'] >= 35 else "#dc2626")
                st.markdown(f"""
                <div class="score-ring-wrap">
                    <div class="score-ring-num" style="color:{score_color};">{fit['score']}</div>
                    <div class="score-ring-label">FIT SCORE / 100</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(fit['score'] / 100)

                st.markdown('<hr class="slim-divider">', unsafe_allow_html=True)
                st.markdown('<p class="row-label">Required Skills Matched</p>', unsafe_allow_html=True)
                if fit["req_matched"]:
                    st.markdown(" ".join(render_pill(s, "green") for s in fit["req_matched"]), unsafe_allow_html=True)
                else:
                    st.markdown('<span style="color:#94a3b8;font-size:13px;">None matched</span>', unsafe_allow_html=True)

                if fit["req_missing"]:
                    st.markdown('<p class="row-label" style="margin-top:12px;">Required Skills Missing</p>', unsafe_allow_html=True)
                    st.markdown(" ".join(render_pill(s, "red") for s in fit["req_missing"]), unsafe_allow_html=True)

                st.markdown('<p class="row-label" style="margin-top:12px;">Preferred Skills Matched</p>', unsafe_allow_html=True)
                if fit["pref_matched"]:
                    st.markdown(" ".join(render_pill(s, "amber") for s in fit["pref_matched"]), unsafe_allow_html=True)
                else:
                    st.markdown('<span style="color:#94a3b8;font-size:13px;">None matched</span>', unsafe_allow_html=True)

                if fit["kw_matched"]:
                    st.markdown('<p class="row-label" style="margin-top:12px;">Keywords Found</p>', unsafe_allow_html=True)
                    st.markdown(" ".join(render_pill(k, "slate") for k in fit["kw_matched"]), unsafe_allow_html=True)

        with right:
            with st.container(border=True):
                render_section_header("Extracted Skills")
                if skills:
                    st.markdown(" ".join(render_pill(s, "blue") for s in skills), unsafe_allow_html=True)
                    st.markdown(f'<p style="font-size:12px;color:#64748b;margin-top:10px;">{len(skills)} skills detected</p>', unsafe_allow_html=True)
                else:
                    st.markdown('<span style="color:#94a3b8;font-size:13px;">No skills detected</span>', unsafe_allow_html=True)

            with st.container(border=True):
                render_section_header("Predicted Category")
                st.markdown(f'<div style="font-size:1.15rem;font-weight:700;color:#0f172a;margin-bottom:4px;">{prediction}</div>', unsafe_allow_html=True)
                if matched.get(prediction):
                    st.markdown(f'<p style="font-size:12px;color:#64748b;margin:0;">Matched signals: {", ".join(matched[prediction][:8])}</p>', unsafe_allow_html=True)

                st.markdown('<hr class="slim-divider">', unsafe_allow_html=True)
                render_section_header("Top Category Scores")
                top_scores = sorted(skill_scores.items(), key=lambda x: x[1], reverse=True)[:6]
                max_s = max(skill_scores.values()) or 1
                for cat, score in top_scores:
                    if score > 0:
                        st.progress(score / max_s, text=f"{cat}  ·  {score} pts")

        # ── Responsible AI ────────────────────────────────────────────────────
        with st.container(border=True):
            render_section_header("Responsible AI Analysis")
            ai1, ai2, ai3 = st.columns(3)

            with ai1:
                st.markdown("**Bias Detection**")
                if bias['has_bias']:
                    st.warning(f"Gender indicators found ({bias['total_bias_words']} words)")
                    if bias['male_words']:
                        st.markdown(f'<p style="font-size:12px;color:#1e293b;"><b>Male signals:</b> {", ".join(bias["male_words"])}</p>', unsafe_allow_html=True)
                    if bias['female_words']:
                        st.markdown(f'<p style="font-size:12px;color:#1e293b;"><b>Female signals:</b> {", ".join(bias["female_words"])}</p>', unsafe_allow_html=True)
                else:
                    st.success("No gender bias words detected")

            with ai2:
                st.markdown("**Fairness Check**")
                if fairness['is_fair']:
                    st.success("Prediction stable after gender neutralization")
                else:
                    st.error("Prediction changed after neutralization")
                    st.caption(f"{fairness['original']} → {fairness['neutralized']}")

            with ai3:
                st.markdown("**Top Influential Features**")
                for i, (feat, imp) in enumerate(features, 1):
                    direction = "↑" if imp > 0 else "↓"
                    st.markdown(
                        f'<div style="font-size:13px;padding:3px 0;color:#1e293b;">'
                        f'<span style="color:#94a3b8;">{i}.</span> <b>{feat}</b> '
                        f'<span style="color:#94a3b8;font-size:11px;">{direction} {abs(imp):.4f}</span></div>',
                        unsafe_allow_html=True
                    )

        if shap_expl is not None:
            with st.expander("SHAP explanation (top contributing terms)"):
                st.caption("SHAP values estimate each term’s contribution to the predicted class for this resume.")
                st.dataframe(shap_expl, use_container_width=True)

    # ── Dataset Overview ──────────────────────────────────────────────────────
    with st.container(border=True):
        render_section_header("Training Dataset")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="stat-card"><div class="stat-card-value">{len(df):,}</div><div class="stat-card-label">Total Resumes</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-card"><div class="stat-card-value">{df["category"].nunique()}</div><div class="stat-card-label">Job Categories</div></div>', unsafe_allow_html=True)
        with c3:
            avg_len = int(df['resume_text'].str.len().mean())
            st.markdown(f'<div class="stat-card"><div class="stat-card-value">{avg_len:,}</div><div class="stat-card-label">Avg Resume Length (chars)</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("Category Distribution"):
            st.bar_chart(df['category'].value_counts())
        # with st.expander("Sample Resumes from Dataset"):
            st.dataframe(df[['category', 'resume_text']].head(10), use_container_width=True)


if __name__ == "__main__":
    main()
