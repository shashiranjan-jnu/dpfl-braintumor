"""AMA reference entries for the manuscript, keyed by the \\cite keys in main.tex.

Titles, authors, volumes and pages were checked on 12 Oct 2026 against PubMed (entries with a PMID), the arXiv
abstract page, Crossref (IEEE entries) or the publisher page. Entries added on 21 Oct 2026
(ahmed2026, adnan2022, ziller2021, tayebi2024, pati2024 and the three datasets) were checked against PubMed,
Crossref or DataCite the same day. build.py orders the list by first citation. padfield2012 and steinke2023 were added on 8 Dec 2026 and
checked against the NeurIPS 2023 proceedings page and the IEEE TIP record (volume, issue, pages, DOI). On 9 Dec 2026
lioluwadare2026, koskela2020, doroshenko2022, deng2009, paszke2019 and holm1979 were added and checked against the
authors' PDFs and the arXiv, PMLR, PoPETs, IEEE and NeurIPS records, and paul2026 gained its article number (PubMed
PMID 42236849). schuirmann1987 was added the same day from the Springer record (volume 15, issue 6, pages 657-680).
gu2025, naidu2021, meva2026, uddin2026 and ponomareva2023 were added and charles2024 set to its SaTML 2025 version on 18 Dec 2026 after checking the USENIX, arXiv, Crossref, PubMed and JAIR records (D155). ranjan2025 was added on 16 Dec 2026 from the authors' accepted version (Procedia Computer Science, ICMLDE 2025) and set to in press on 18 Dec 2026 after the authors confirmed acceptance; add volume, pages and DOI on publication.
On 16 Dec 2026 ganesh2024, charles2024, choquettechoo2024, zhu2022, feldman2021, chua2024, wu2019, ganesh2025,
schuchardt2025 and knolle2026b were added for Proposition 1 and checked against the arXiv, ICLR, PMLR, NeurIPS, COLM
and CVF records (knolle2026b against its PDF, v1 of 15 Sep 2026).
On 16 Dec 2026 swati2019, deepak2019, tahosin2026 (from the authors' published PDF, IEEE JBHI), blanchard2017,
yin2018 and guerraoui2021 were added for the Introduction and checked against the publisher, NeurIPS, PMLR and EPFL/dblp records.
LaTeX markup is allowed. Journal abbreviations follow the NLM catalogue.
"""
REFS = {
    "swati2019": "Swati ZNK, Zhao Q, Kabir M, et al. Brain tumor classification for MR images using transfer learning and "
                 "fine-tuning. \\textit{Comput Med Imaging Graph}. 2019;75:34-46. doi:10.1016/j.compmedimag.2019.05.001",
    "deepak2019": "Deepak S, Ameer PM. Brain tumor classification using deep CNN features via transfer learning. "
                  "\\textit{Comput Biol Med}. 2019;111:103345. doi:10.1016/j.compbiomed.2019.103345",
    "tahosin2026": "Tahosin MS, Sheakh MA, Alam MJ, et al. FedVGM: enhancing federated learning performance on "
                   "multi-dataset medical images with XAI. \\textit{IEEE J Biomed Health Inform}. 2026;30(2):1272-1285. "
                   "doi:10.1109/JBHI.2025.3600361",
    "yin2018": "Yin D, Chen Y, Ramchandran K, Bartlett P. Byzantine-robust distributed learning: towards optimal "
               "statistical rates. In: \\textit{Proceedings of the 35th International Conference on Machine Learning}. "
               "PMLR; 2018;80:5650-5659.",
    "guerraoui2021": "Guerraoui R, Gupta N, Pinot R, Rouault S, Stephan J. Differential privacy and Byzantine resilience "
                     "in SGD: do they add up? In: \\textit{Proceedings of the 2021 ACM Symposium on Principles of "
                     "Distributed Computing}. ACM; 2021:391-401. doi:10.1145/3465084.3467919",
    "ganesh2024": "Ganesh A. Tight group-level DP guarantees for DP-SGD with sampling via mixture of Gaussians "
                  "mechanisms. \\textit{arXiv}. Preprint posted online 2024. arXiv:2401.10294",
    "charles2024": "Charles Z, Ganesh A, McKenna R, et al. Learning with user-level differential privacy under fixed "
                   "compute budgets. In: \\textit{2025 IEEE Conference on Secure and Trustworthy Machine Learning "
                   "(SaTML)}. IEEE; 2025:901-920. doi:10.1109/SaTML64287.2025.00055",
    "choquettechoo2024": "Choquette-Choo CA, Ganesh A, Steinke T, Thakurta AG. Privacy amplification for matrix "
                         "mechanisms. In: \\textit{The Twelfth International Conference on Learning Representations}. "
                         "2024.",
    "zhu2022": "Zhu Y, Dong J, Wang YX. Optimal accounting of differential privacy via characteristic function. In: "
               "\\textit{Proceedings of the 25th International Conference on Artificial Intelligence and Statistics}. "
               "PMLR; 2022;151:4782-4817.",
    "feldman2021": "Feldman V, Zrnic T. Individual privacy accounting via a R\\'{e}nyi filter. In: \\textit{Advances in "
                   "Neural Information Processing Systems 34}. 2021.",
    "chua2024": "Chua L, Ghazi B, Huang Y, et al. Mind the privacy unit! User-level differential privacy for language "
                "model fine-tuning. In: \\textit{First Conference on Language Modeling}. 2024.",
    "wu2019": "Wu B, Zhao S, Sun G, et al. P3SGD: patient privacy preserving SGD for regularizing deep CNNs in "
              "pathological image classification. In: \\textit{2019 IEEE/CVF Conference on Computer Vision and Pattern "
              "Recognition}. IEEE; 2019:2099-2108. doi:10.1109/CVPR.2019.00220",
    "ganesh2025": "Ganesh A. Tighter privacy analysis for truncated Poisson sampling. \\textit{arXiv}. Preprint posted "
                  "online 2025. arXiv:2508.15089",
    "schuchardt2025": "Schuchardt J, Dalirrooyfard M, Guzelkabaagac J, et al. Privacy amplification by structured "
                      "subsampling for deep differentially private time series forecasting. In: \\textit{Proceedings of "
                      "the 42nd International Conference on Machine Learning}. PMLR; 2025;267:53501-53556.",
    "knolle2026b": "Knolle MA, Menten MJ, Lux L, et al. Memorisation bias in medical AI. \\textit{arXiv}. Preprint posted "
                   "online September 15, 2026. arXiv:2609.17223",
    "ranjan2025": "Ranjan S, N P. Robust federated aggregation for untrusted data using direction-aware gravitational "
                  "weighting. \\textit{Procedia Comput Sci}. In press. Presented at: International Conference on "
                  "Machine Learning and Data Engineering (ICMLDE 2025).",
    "schuirmann1987": "Schuirmann DJ. A comparison of the two one-sided tests procedure and the power approach for "
                      "assessing the equivalence of average bioavailability. \\textit{J Pharmacokinet Biopharm}. "
                      "1987;15(6):657-680. doi:10.1007/BF01068419",
    "lioluwadare2026": "Li X, Oluwadare S. Duplicate- and patient-overlap leakage in brain MRI tumor classification: "
                       "a multi-model evaluation. \\textit{arXiv}. Preprint posted online November 20, 2026. "
                       "arXiv:2611.28161",
    "doroshenko2022": "Doroshenko V, Ghazi B, Kamath P, Kumar R, Manurangsi P. Connect the dots: tighter discrete "
                      "approximations of privacy loss distributions. \\textit{Proc Priv Enhancing Technol}. "
                      "2022;2022(4):552-570. doi:10.56553/popets-2022-0122",
    "paszke2019": "Paszke A, Gross S, Massa F, et al. PyTorch: an imperative style, high-performance deep learning "
                  "library. In: \\textit{Advances in Neural Information Processing Systems 32}. Curran Associates; "
                  "2019:8024-8035.",
    "holm1979": "Holm S. A simple sequentially rejective multiple test procedure. \\textit{Scand J Stat}. "
                "1979;6(2):65-70.",
    "sheller2020": "Sheller MJ, Edwards B, Reina GA, et al. Federated learning in medicine: facilitating "
                   "multi-institutional collaborations without sharing patient data. \\textit{Sci Rep}. "
                   "2020;10(1):12598. doi:10.1038/s41598-020-69250-1",
    "pati2022": "Pati S, Baid U, Edwards B, et al. Federated learning enables big data for rare cancer boundary "
                "detection. \\textit{Nat Commun}. 2022;13(1):7346. doi:10.1038/s41467-022-33407-5",
    "albalawi2024": "Albalawi E, T R M, Thakur A, et al. Integrated approach of federated learning with transfer "
                    "learning for classification and diagnosis of brain tumor. \\textit{BMC Med Imaging}. "
                    "2024;24(1):110. doi:10.1186/s12880-024-01261-0",
    "mastoi2025": "Mastoi QU, Latif S, Brohi S, et al. Explainable AI in medical imaging: an interpretable and "
                  "collaborative federated learning model for brain tumor classification. \\textit{Front Oncol}. "
                  "2025;15:1535478. doi:10.3389/fonc.2025.1535478",
    "muntaqim2025": "Muntaqim MDZ, Smrity TA. Federated learning framework for brain tumor detection using MRI images "
                    "in non-IID data distributions. \\textit{J Imaging Inform Med}. 2025;38(6):3909-3927. "
                    "doi:10.1007/s10278-025-01484-9",
    "paul2026": "Paul M, Tiwari A, Barmashe B, Rai K, Panwar VS. Federated MobileNetV2 with ensemble meta-learning "
                "for privacy-preserving brain tumor classification. \\textit{Sci Rep}. 2026;16(1):25401. "
                "doi:10.1038/s41598-026-55847-5",
    "vangala2026": "Vangala BP, Guda S, Peddi L, Vangala N. Scores that hold, benchmarks that leak: measuring dataset "
                   "contamination in public brain-tumor MRI classification. \\textit{arXiv}. Preprint posted online "
                   "September 30, 2026. arXiv:2610.00421",
    "lakshmi2026": "Lakshmi Vasanthi K, Sree Darshne J, Venkatasubbu P, Ramasubramanian P. A federated multimodal deep "
                   "learning framework for brain tumor classification using MRI. \\textit{Front Artif Intell}. "
                   "2026;9:1754000. doi:10.3389/frai.2026.1754000",
    "qazi2026": "Qazi EUH, Al-Ghanem WK, Faheem MH, Ullah H. Federated learning framework for privacy-preserving "
                "explainable AI-driven clinical decision-making. \\textit{IEEE J Biomed Health Inform}. Published "
                "online 2026. doi:10.1109/JBHI.2026.3679499",
    "padfield2012": "Padfield D. Masked object registration in the Fourier domain. \\textit{IEEE Trans Image Process}. "
                    "2012;21(5):2706-2718. doi:10.1109/TIP.2011.2181402",
    "steinke2023": "Steinke T, Nasr M, Jagielski M. Privacy auditing with one (1) training run. In: \\textit{Advances in "
                   "Neural Information Processing Systems 36 (NeurIPS 2023)}. 2023. arXiv:2305.08846",
    "abadi2016": "Abadi M, Chu A, Goodfellow I, et al. Deep learning with differential privacy. In: \\textit{Proceedings "
                 "of the 2016 ACM SIGSAC Conference on Computer and Communications Security}. ACM; 2016:308-318. "
                 "doi:10.1145/2976749.2978318",
    "gupta2026": "Gupta S, Gupta M, Kumar R, Abraham A. A federated learning and explainable AI framework for "
                 "privacy-preserving brain tumor diagnosis using multi-institutional MRI data. \\textit{IEEE Access}. "
                 "2026;14:22630-22643. doi:10.1109/ACCESS.2026.3660305",
    "kaissis2021": "Kaissis G, Ziller A, Passerat-Palmbach J, et al. End-to-end privacy preserving deep learning on "
                   "multi-institutional medical imaging. \\textit{Nat Mach Intell}. 2021;3(6):473-484. "
                   "doi:10.1038/s42256-021-00337-8",
    "ziller2024": "Ziller A, Mueller TT, Stieger S, et al. Reconciling privacy and accuracy in AI for medical imaging. "
                  "\\textit{Nat Mach Intell}. 2024;6(7):764-774. doi:10.1038/s42256-024-00858-y",
    "knolle2026": "Knolle MA, Menten MJ, Jungmann F, et al. Disparate privacy risks from medical AI. \\textit{Nature}. "
                  "2026;656(8126):192-198. doi:10.1038/s41586-026-10688-0",
    "saifullah2024": "Saifullah S, Mercier D, Lucieri A, Dengel A, Ahmed S. The privacy-explainability trade-off: "
                     "unraveling the impacts of differential privacy and federated learning on attribution methods. "
                     "\\textit{Front Artif Intell}. 2024;7:1236947. doi:10.3389/frai.2024.1236947",
    "manna2024": "Manna S, Sett N. Reconciling privacy and explainability in high-stakes: a systematic inquiry. "
                 "\\textit{Trans Mach Learn Res}. 2025. arXiv:2412.20798",
    "schuchardt2024": "Schuchardt J, Stoian M, Kosmala A, G\\\"{u}nnemann S. Unified mechanism-specific amplification by "
                      "subsampling and group privacy amplification. In: \\textit{Advances in Neural Information "
                      "Processing Systems 37 (NeurIPS 2024)}. 2024. arXiv:2403.04867",
    "li2019": "Li W, Milletar\\`{i} F, Xu D, et al. Privacy-preserving federated brain tumour segmentation. In: "
              "\\textit{Machine Learning in Medical Imaging (MLMI 2019)}. Lecture Notes in Computer Science, vol 11861. "
              "Springer; 2019:133-141. doi:10.1007/978-3-030-32692-0\\_16",
    "debosch2026": "De Bosch MMV, Protani A, Taiello R, et al. The interplay between explainability and differential "
                   "privacy in federated healthcare. In: \\textit{BRIDGE 2025 and DeCaF 2025, held in conjunction with "
                   "MICCAI 2025}. Lecture Notes in Computer Science, vol 16135. Springer; 2026:131-142. "
                   "doi:10.1007/978-3-032-05663-4\\_13",
    "duong2026": "Duong TL, Maswita PW, Sumaryada T, et al. Does the quantum layer help? A leakage-aware benchmark of "
                 "hybrid quantum-classical models for brain tumor MRI classification. \\textit{Diagnostics}. "
                 "2026;16(21):3485. doi:10.3390/diagnostics16213485",
    "cheng2015": "Cheng J, Huang W, Cao S, et al. Enhanced performance of brain tumor classification via tumor region "
                 "augmentation and partition. \\textit{PLoS One}. 2015;10(10):e0140381. "
                 "doi:10.1371/journal.pone.0140381",
    "hsu2019": "Hsu TMH, Qi H, Brown M. Measuring the effects of non-identical data distribution for federated visual "
               "classification. \\textit{arXiv}. Preprint posted online 2019. arXiv:1909.06335",
    "he2016": "He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: \\textit{Proceedings of "
              "the IEEE Conference on Computer Vision and Pattern Recognition}. IEEE; 2016:770-778. "
              "doi:10.1109/CVPR.2016.90",
    "mcmahan2017": "McMahan HB, Moore E, Ramage D, Hampson S, Ag\\\"uera y Arcas B. Communication-efficient learning of "
                   "deep networks from decentralized data. In: \\textit{Proceedings of the 20th International "
                   "Conference on Artificial Intelligence and Statistics}. PMLR; 2017;54:1273-1282.",
    "mironov2017": "Mironov I. R\\'enyi differential privacy. In: \\textit{Proceedings of the 30th IEEE Computer "
                   "Security Foundations Symposium}. IEEE; 2017:263-275. doi:10.1109/CSF.2017.11",
    "yousefpour2021": "Yousefpour A, Shilov I, Sablayrolles A, et al. Opacus: user-friendly differential privacy "
                      "library in PyTorch. \\textit{arXiv}. Preprint posted online 2021. "
                      "arXiv:2109.12298",
    "papernot2022": "Papernot N, Steinke T. Hyperparameter tuning with R\\'enyi differential privacy. In: "
                    "\\textit{International Conference on Learning Representations}. 2022. arXiv:2110.03620",
    "dwork2014": "Dwork C, Roth A. The algorithmic foundations of differential privacy. \\textit{Found Trends Theor "
                 "Comput Sci}. 2014;9:211-407. doi:10.1561/0400000042",
    "mcmahan2018": "McMahan HB, Ramage D, Talwar K, Zhang L. Learning differentially private recurrent language "
                   "models. \\textit{arXiv}. Preprint posted online 2017. arXiv:1710.06963",
    "li2020": "Li T, Sahu AK, Zaheer M, Sanjabi M, Talwalkar A, Smith V. Federated optimization in heterogeneous "
              "networks. In: \\textit{Proceedings of Machine Learning and Systems}. 2020;2:429-450.",
    "karimireddy2020": "Karimireddy SP, Kale S, Mohri M, Reddi S, Stich S, Suresh AT. SCAFFOLD: stochastic "
                       "controlled averaging for federated learning. In: \\textit{Proceedings of the 37th "
                       "International Conference on Machine Learning}. PMLR; 2020;119:5132-5143.",
    "carlini2022": "Carlini N, Chien S, Nasr M, Song S, Terzis A, Tram\\`er F. Membership inference attacks from first "
                   "principles. In: \\textit{2022 IEEE Symposium on Security and Privacy}. IEEE; 2022:1897-1914. "
                   "doi:10.1109/SP46214.2022.9833649",
    "selvaraju2017": "Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: visual explanations "
                     "from deep networks via gradient-based localization. In: \\textit{Proceedings of the IEEE "
                     "International Conference on Computer Vision}. IEEE; 2017:618-626. doi:10.1109/ICCV.2017.74",
    "chattopadhay2018": "Chattopadhay A, Sarkar A, Howlader P, Balasubramanian VN. Grad-CAM++: generalized "
                        "gradient-based visual explanations for deep convolutional networks. In: \\textit{2018 IEEE "
                        "Winter Conference on Applications of Computer Vision}. IEEE; 2018:839-847. "
                        "doi:10.1109/WACV.2018.00097",
    "sundararajan2017": "Sundararajan M, Taly A, Yan Q. Axiomatic attribution for deep networks. In: "
                        "\\textit{Proceedings of the 34th International Conference on Machine Learning}. PMLR; "
                        "2017;70:3319-3328.",
    "petsiuk2018": "Petsiuk V, Das A, Saenko K. RISE: randomized input sampling for explanation of black-box models. "
                   "In: \\textit{Proceedings of the British Machine Vision Conference}. 2018. arXiv:1806.07421",
    "adebayo2018": "Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. In: "
                   "\\textit{Advances in Neural Information Processing Systems 31}. 2018. arXiv:1810.03292",
    "ahmed2026": "Ahmed MM, Adebayo UO, Othman ZK, et al. Artificial intelligence in neuro-oncology imaging: "
                 "advancing brain tumor detection, grading, and treatment response evaluation. \\textit{Intell Oncol}. "
                 "2026;2(3):100071. doi:10.1016/j.intonc.2026.100071",
    "jung2026": "Jung JH, Sunwoo L, Ji H, Yoo S, Park JE, Lee JG. Deep learning-based segmentation of small-volume brain "
                "metastases in lung cancer patients. \\textit{Intell Oncol}. 2026;2(2):100049. "
                "doi:10.1016/j.intonc.2026.100049",
    "li2026": "Li D, Wei J, L\\\"{u} Q, Le J, Liao X. Privacy-preserving medical image processing based on cryptography "
              "primitives: a review of methods. \\textit{Intell Oncol}. 2026;2(4):100083. doi:10.1016/j.intonc.2026.100083",
    "cai2025": "Cai W. DeepSeek AI: transforming medical AI with cost-efficiency, transparency, and privacy preservation. "
               "\\textit{Intell Oncol}. 2025;1(2):172-175. doi:10.1016/j.intonc.2025.03.006",
    "ziller2021": "Ziller A, Usynin D, Braren R, Makowski M, Rueckert D, Kaissis G. Medical imaging deep learning with "
                  "differential privacy. \\textit{Sci Rep}. 2021;11(1):13524. doi:10.1038/s41598-021-93030-0",
    "tayebi2024": "Tayebi Arasteh S, Ziller A, Kuhl C, et al. Preserving fairness and diagnostic accuracy in private "
                  "large-scale AI models for medical imaging. \\textit{Commun Med (Lond)}. 2024;4(1):46. "
                  "doi:10.1038/s43856-024-00462-6",
    "pati2024": "Pati S, Kumar S, Varma A, et al. Privacy preservation for federated learning in health care. "
                "\\textit{Patterns (N Y)}. 2024;5(7):100974. doi:10.1016/j.patter.2024.100974",
    "gu2025": "Gu X, Li M, Xiong L. DP-BREM: differentially-private and Byzantine-robust federated learning with "
              "client momentum. In: \\textit{Proceedings of the 34th USENIX Security Symposium}. USENIX Association; "
              "2025:3065-3082. \\url{https://www.usenix.org/conference/usenixsecurity25/presentation/gu-xiaolan}",
    "naidu2021": "Naidu R, Priyanshu A, Kumar A, Kotti S, Wang H, Mireshghallah F. When differential privacy meets "
                 "interpretability: a case study. \\textit{arXiv}. Preprint posted online June 25, 2021. "
                 "arXiv:2106.13203",
    "meva2026": "Meva D, Popat K. Train-test near-duplicate audit of a brain tumor MRI benchmark and evaluation of "
                "frequency-domain feature fusion. \\textit{Biomed Mater Sci}. 2026;1(1):15. "
                "doi:10.1186/s44495-026-00016-z",
    "uddin2026": "Uddin AMN, Ferdouse KM. Data leakage and unverified provenance in public brain tumor MRI datasets: a "
                 "systematic audit. \\textit{J Imaging Inform Med}. Published online November 3, 2026. "
                 "doi:10.1007/s10278-026-02489-8",
    "ponomareva2023": "Ponomareva N, Hazimeh H, Kurakin A, et al. How to DP-fy ML: a practical guide to machine learning "
                      "with differential privacy. \\textit{J Artif Intell Res}. 2023;77:1113-1201. "
                      "doi:10.1613/jair.1.14649",
    "chengdata": "[dataset] Cheng J. Brain tumor dataset. figshare. Version 8. 2024. "
                 "doi:10.6084/m9.figshare.1512427.v8",
    "sartajdata": "[dataset] Bhuvaji S, Kadam A, Bhumkar P, Dedge S, Kanchan S. Brain tumor classification (MRI). "
                  "Kaggle. Version 3. 2020. doi:10.34740/kaggle/dsv/1183165",
    "zenodocode": "[dataset] Ranjan S, N P. Code and frozen results for: PLAX-FL, patient-level, audited and explainable "
                  "federated learning for brain tumour MRI classification. Zenodo. "
                  "2026. [CHECK: release version and DOI]",
    "br35hdata": "[dataset] Hamada A. Br35H :: Brain tumor detection 2020. Kaggle. Version 12. Accessed October 1, 2026. "
                 "\\url{https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection}",
}
