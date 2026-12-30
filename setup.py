"""
Setup configuration for Cloud-Only Clinical Differential Diagnosis.
"""

from setuptools import find_packages, setup

setup(
    name="clinical-differential-diagnosis",
    version="3.0.0",
    author="CV Projects",
    description="Cloud-only Clinical Differential Diagnosis API (Groq/OpenRouter + TF-IDF RAG)",
    packages=find_packages(where="."),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=[
        "httpx>=0.27.0",
        "requests>=2.31.0",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "scikit-learn>=1.4.0",
        "scipy>=1.13.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.30.0",
        "slowapi>=0.1.9",
        "redis>=5.0.7",
        "prometheus-client>=0.20.0",
        "pyyaml>=6.0.1",
        "pydantic>=2.7.0",
        "pydantic-settings>=2.3.0",
        "python-dotenv>=1.0.1",
        "loguru>=0.7.2",
    ],
    entry_points={
        "console_scripts": [
            "clinical-serve=src.api.main:main",
            "clinical-demo=src.demo.app:main",
            "clinical-pipeline=scripts.run_pipeline:main",
            "clinical-build-kb=scripts.build_kb_index:main",
        ]
    },
)
