# Physics-consistent Full Waveform Inversion via Interactive Multi-modal Diffusion Network

**Abstract**  

Full waveform inversion (FWI), as a cutting-edge imaging technology in geophysical exploration, is a pivotal tool for delineating subsurface spatial structures.
Recently, deep learning FWI (DL-FWI) has gained prominence due to superior computational efficiency, positioning it as a research frontier.
However, the spatio-temporal mismatch in DL-FWI between time-series waveforms and spatial velocity models causes the network to fall into local optima with limited generalization.
In this paper, we propose a multi-modal DifFusion network with dual-path interaction for Full Waveform Inversion (DiFusion-FWI).
Our key idea is to enable the network to obtain more physical information via extensive feature interaction of multimodal data, thereby alleviating the spatio-temporal mismatch.

---


"fwi_dataset.py" encapsulates the FWI data and their set of related operations.  

"metrics.py" encapsulates our metrics calculation functions and some of the methods for logging metrics.  

"data_processing.py" provides most of the processing required to get multi-modal input data for velocity models.  

"train.py" is used to train our approach and the comparison approaches. 
Thus, it can be used for both conventional end-to-end network and diffusion model training.  

"diffusion_eval.py" is used to test the trained diffusion model. 
Thus, our approach is tested with this code.  

"comparison_eval.py" provides tests for end-to-end networks. 
Therefore, it is used to test the comparison algorithms.  

"utils.py" provides some common methods.

Your execution order: 
1. Read ./data/README.md, and download all velocity models.
2. Run "data_processing.py" to generate multi-modal input.
3. According to the print results of "data_processing.py", change the maximum and minimum values of "configuration/dataset_config.json".
4. Run "train.py"
5. Run "diffusion_eval.py" (If you are training a comparison algorithm, then run "comparison_eval.py")

---
Inversion Result:
![image](inversion_comparison.png)
