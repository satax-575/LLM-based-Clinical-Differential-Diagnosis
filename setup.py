"""
Setup configuration for LLM-based Clinical Differential Diagnosis.
"""

from setuptools import setup, find_packages

setup(
    name="clinical-differential-diagnosis",
    version="1.0.0",
    author="CV Projects",
    description="End-to-end Biomedical NLP pipeline for ranked differential diagnosis",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.40.0",
        "spacy>=3.7.4",
        "scispacy>=0.5.4",
        "faiss-cpu>=1.8.0",
        "sentence-transformers>=2.7.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "scikit-learn>=1.4.0",
        "pyyaml>=6.0.1",
        "loguru>=0.7.2",
    ],
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    entry_points={
        "console_scripts": [
            "qlora-clinical-serve=src.api.main:main",
            "qlora-clinical-demo=src.demo.app:main",
            "qlora-clinical-pipeline=scripts.run_pipeline:main",
            "qlora-clinical-build-kb=scripts.build_faiss_index:main",
        ]
    },
)
