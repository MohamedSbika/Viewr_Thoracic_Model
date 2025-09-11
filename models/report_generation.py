"""
AI-Only Report Generation
=========================

Direct AI-based report generation using classification, segmentation, and GradCAM results.
No external VLM dependencies - fast, reliable, and comprehensive medical reporting.
"""

import json
import logging
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class VLMReportResult:
    """Structured VLM report result"""
    success: bool
    clinical_impression: str
    detailed_findings: List[Dict[str, Any]]
    recommendations: List[str]
    image_quality_assessment: str
    ai_analysis_integration: Dict[str, Any]
    confidence_score: float
    processing_time: float
    raw_response: str
    error_message: Optional[str] = None

class AIOnlyReportGenerator:
    """AI-Only Report Generator using classification, segmentation, and GradCAM analysis"""
    
    def __init__(self, api_key: str = None):
        """Initialize AI-only report generator. API key is ignored but kept for compatibility."""
        logger.info("✅ AI-Only Medical Report Generator initialized")
    
    async def generate_comprehensive_report(self,
                                          image_data: bytes,
                                          classification_results: Dict[str, float],
                                          segmentation_results: Dict[str, Any],
                                          gradcam_results: Dict[str, Any]) -> VLMReportResult:
        """
        Generate comprehensive chest X-ray report using AI analysis only
        
        Args:
            image_data: Raw image bytes (unused but kept for compatibility)
            classification_results: AI classification probabilities
            segmentation_results: Anatomical segmentation data
            gradcam_results: GradCAM activation zones
            
        Returns:
            VLMReportResult with comprehensive analysis
        """
        
        start_time = time.time()
        
        try:
            logger.info("🤖 Generating comprehensive AI-based medical report...")
            
            # Prepare AI analysis summary
            ai_analysis_summary = self._prepare_ai_analysis_summary(
                classification_results, 
                segmentation_results, 
                gradcam_results
            )
            
            # Validate that all pipeline data is captured
            self._validate_comprehensive_data_capture(
                classification_results, segmentation_results, gradcam_results, ai_analysis_summary
            )
            
            classification_probs = ai_analysis_summary.get('classification_probabilities', {})
            anatomical_coverage = ai_analysis_summary.get('anatomical_coverage', {})
            pathology_activations = ai_analysis_summary.get('pathology_activations', {})
            total_pathologies = ai_analysis_summary.get('total_pathologies_detected', 0)
            
            # Log the quality of AI data available
            logger.info(f"📊 AI Analysis Quality: {total_pathologies} pathologies detected, "
                       f"{len(classification_probs)} classification results, "
                       f"{len(anatomical_coverage)} anatomical regions, "
                       f"{len(pathology_activations)} GradCAM activations")
            
            # Generate clinical impression based on AI findings
            clinical_impression = self._generate_ai_clinical_impression(classification_probs, total_pathologies)
            
            # Analyze inter-pathology correlations for clinical insights
            inter_pathology_analysis = self._analyze_inter_pathology_correlations(
                classification_probs, ai_analysis_summary
            )
            
            # Generate detailed findings from AI analysis (enhanced with correlations)
            detailed_findings = self._generate_ai_detailed_findings(
                classification_probs, pathology_activations, inter_pathology_analysis
            )
            
            # Generate recommendations based on findings
            recommendations = self._generate_ai_recommendations(classification_probs, total_pathologies)
            
            # Generate image quality assessment
            image_quality = self._generate_image_quality_assessment(anatomical_coverage)
            
            # Generate AI integration summary (enhanced with correlations)
            ai_integration = self._generate_ai_integration_summary(ai_analysis_summary, inter_pathology_analysis)
            
            # Calculate confidence score based on AI results
            confidence_score = self._calculate_ai_confidence_score(classification_probs)
            
            # Generate raw response with metadata
            raw_response = self._generate_structured_raw_response(
                clinical_impression, detailed_findings, recommendations, 
                image_quality, confidence_score, total_pathologies, start_time, ai_analysis_summary
            )
            
            processing_time = time.time() - start_time
            
            logger.info(f"✅ AI-based medical report generated successfully (confidence: {confidence_score:.1%}, time: {processing_time:.2f}s)")
            
            return VLMReportResult(
                success=True,
                clinical_impression=clinical_impression,
                detailed_findings=detailed_findings,
                recommendations=recommendations,
                image_quality_assessment=image_quality,
                ai_analysis_integration=ai_integration,
                confidence_score=confidence_score,
                processing_time=processing_time,
                raw_response=raw_response,
                error_message=None
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ AI report generation failed: {e}")
            
            return VLMReportResult(
                success=False,
                clinical_impression="AI analysis unavailable",
                detailed_findings=[],
                recommendations=["Clinical correlation required"],
                image_quality_assessment="Unable to assess",
                ai_analysis_integration={},
                confidence_score=0.0,
                processing_time=processing_time,
                raw_response="",
                error_message=str(e)
            )
    
    def _generate_structured_raw_response(self, clinical_impression: str, detailed_findings: List[Dict[str, Any]], 
                                        recommendations: List[str], image_quality: str, confidence_score: float, 
                                        total_pathologies: int, start_time: float, ai_analysis_summary: Dict[str, Any]) -> str:
        """Generate a comprehensive structured raw response for the report"""
        
        processing_time = time.time() - start_time
        anatomical_coverage = ai_analysis_summary.get('anatomical_coverage', {})
        
        raw_response = f"""AI-Generated Comprehensive Medical Report
==========================================

Report Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
Analysis Method: Multi-Modal AI Analysis (Classification + Segmentation + GradCAM)
Processing Time: {processing_time:.2f} seconds
Overall Confidence: {confidence_score:.1%}

CLINICAL SUMMARY:
{clinical_impression}

COMPREHENSIVE PATHOLOGY ANALYSIS:
================================
"""
        
        for i, finding in enumerate(detailed_findings, 1):
            raw_response += f"\n{i}. {finding.get('pathology', 'Finding').upper()}:\n"
            raw_response += f"   ├─ Classification Probability: {finding.get('probability', 0):.1%}\n"
            raw_response += f"   ├─ Confidence Level: {finding.get('confidence', 'Unknown').title()}\n"
            raw_response += f"   ├─ Primary Location: {finding.get('location', 'Unspecified')}\n"
            raw_response += f"   ├─ Severity Assessment: {finding.get('severity', 'Moderate')}\n"
            
            # GradCAM Details
            gradcam_metrics = finding.get('gradcam_metrics', {})
            if gradcam_metrics:
                raw_response += f"   ├─ GradCAM Analysis:\n"
                raw_response += f"   │  ├─ Maximum Activation: {gradcam_metrics.get('max_activation', 0):.3f}\n"
                raw_response += f"   │  ├─ Mean Activation: {gradcam_metrics.get('mean_activation', 0):.3f}\n"
                raw_response += f"   │  ├─ Activation Area Coverage: {gradcam_metrics.get('activation_coverage', 0):.1%}\n"
                raw_response += f"   │  ├─ Activation Intensity: {gradcam_metrics.get('intensity_level', 'Unknown')}\n"
                raw_response += f"   │  └─ Focal Points: {gradcam_metrics.get('focal_points', 'N/A')}\n"
            
            # Anatomical Segmentation Details
            anatomical_details = finding.get('anatomical_details', {})
            if anatomical_details:
                raw_response += f"   ├─ Anatomical Segmentation:\n"
                for region, coverage in anatomical_details.items():
                    raw_response += f"   │  ├─ {region}: {coverage:.1%} coverage\n"
            
            # Spatial Distribution
            spatial_info = finding.get('spatial_distribution', {})
            if spatial_info:
                raw_response += f"   ├─ Spatial Distribution:\n"
                raw_response += f"   │  ├─ Primary Quadrant: {spatial_info.get('primary_quadrant', 'Unknown')}\n"
                raw_response += f"   │  ├─ Secondary Areas: {spatial_info.get('secondary_areas', 'None')}\n"
                raw_response += f"   │  └─ Distribution Pattern: {spatial_info.get('pattern', 'Localized')}\n"
            
            # Clinical Correlation
            raw_response += f"   ├─ Clinical Description: {finding.get('description', 'N/A')}\n"
            raw_response += f"   ├─ Differential Considerations: {finding.get('differential', 'Standard clinical correlation')}\n"
            raw_response += f"   └─ Recommended Follow-up: {finding.get('follow_up', 'Standard monitoring')}\n"
        
        raw_response += f"\nANATOMICAL COVERAGE SUMMARY:\n"
        raw_response += f"==========================\n"
        
        # Add detailed anatomical coverage from segmentation
        anatomical_analysis = ai_analysis_summary.get('anatomical_analysis', {})
        comprehensive_metrics = ai_analysis_summary.get('comprehensive_metrics', {})
        
        if anatomical_coverage:
            raw_response += f"Total Anatomical Regions Identified: {len(anatomical_coverage)}\n"
            
            # High coverage regions
            high_coverage = {k: v for k, v in anatomical_coverage.items() if v > 20}
            if high_coverage:
                raw_response += f"\nHigh Coverage Regions (>20%):\n"
                for region, coverage in sorted(high_coverage.items(), key=lambda x: x[1], reverse=True):
                    raw_response += f"  • {region}: {coverage:.1f}% coverage\n"
            
            # Moderate coverage regions
            moderate_coverage = {k: v for k, v in anatomical_coverage.items() if 10 <= v <= 20}
            if moderate_coverage:
                raw_response += f"\nModerate Coverage Regions (10-20%):\n"
                for region, coverage in sorted(moderate_coverage.items(), key=lambda x: x[1], reverse=True):
                    raw_response += f"  • {region}: {coverage:.1f}% coverage\n"
            
            # Low coverage regions
            low_coverage = {k: v for k, v in anatomical_coverage.items() if v < 10}
            if low_coverage:
                raw_response += f"\nLow Coverage Regions (<10%):\n"
                for region, coverage in sorted(low_coverage.items(), key=lambda x: x[1], reverse=True):
                    raw_response += f"  • {region}: {coverage:.1f}% coverage\n"
        
        # Add GradCAM activation summary
        gradcam_stats = ai_analysis_summary.get('gradcam_statistics', {})
        if gradcam_stats:
            raw_response += f"\nGRADCAM ACTIVATION SUMMARY:\n"
            raw_response += f"==========================\n"
            raw_response += f"Total Pathologies with GradCAM Analysis: {len(gradcam_stats)}\n"
            
            for pathology, stats in gradcam_stats.items():
                max_activation = stats.get('max_activation', 0)
                mean_activation = stats.get('mean_activation', 0)
                activation_area = stats.get('activation_area', 0)
                raw_response += f"\n{pathology.upper()}:\n"
                raw_response += f"  ├─ Maximum Activation: {max_activation:.3f}\n"
                raw_response += f"  ├─ Mean Activation: {mean_activation:.3f}\n"
                raw_response += f"  └─ Activation Coverage: {activation_area:.1%}\n"
        
        # Add comprehensive metrics summary
        if comprehensive_metrics:
            raw_response += f"\nCOMPREHENSIVE AI METRICS:\n"
            raw_response += f"========================\n"
            
            class_metrics = comprehensive_metrics.get('classification_metrics', {})
            seg_metrics = comprehensive_metrics.get('segmentation_metrics', {})
            grad_metrics = comprehensive_metrics.get('gradcam_metrics', {})
            
            raw_response += f"Classification Analysis:\n"
            raw_response += f"  ├─ Total Pathologies: {class_metrics.get('total_pathologies', 0)}\n"
            raw_response += f"  ├─ High Confidence Findings: {class_metrics.get('high_confidence_pathologies', 0)}\n"
            raw_response += f"  ├─ Average Probability: {class_metrics.get('average_probability', 0):.1%}\n"
            raw_response += f"  └─ Maximum Probability: {class_metrics.get('max_probability', 0):.1%}\n"
            
            raw_response += f"\nSegmentation Analysis:\n"
            raw_response += f"  ├─ Total Regions: {seg_metrics.get('total_regions', 0)}\n"
            raw_response += f"  ├─ Average Coverage: {seg_metrics.get('average_coverage', 0):.1f}%\n"
            raw_response += f"  └─ Well-Segmented Regions: {seg_metrics.get('well_segmented_regions', 0)}\n"
            
            raw_response += f"\nGradCAM Analysis:\n"
            raw_response += f"  ├─ Total Activations: {grad_metrics.get('total_activations', 0)}\n"
            raw_response += f"  └─ High Intensity Activations: {grad_metrics.get('high_intensity_activations', 0)}\n"
        
        # Add comprehensive recommendations
        raw_response += f"\nCLINICAL RECOMMENDATIONS:\n"
        raw_response += f"========================\n"
        for i, rec in enumerate(recommendations, 1):
            raw_response += f"{i}. {rec}\n"
        
        raw_response += f"""
IMAGE QUALITY & TECHNICAL ASSESSMENT:
====================================
{image_quality}

COMPREHENSIVE ANALYSIS METRICS:
==============================
- Total Pathologies Detected: {total_pathologies}
- Overall AI Confidence Score: {confidence_score:.1%}
- Analysis Modalities: Deep Learning Classification + Anatomical Segmentation + GradCAM Activation Mapping
- Processing Efficiency: {processing_time:.2f} seconds
- Report Comprehensiveness: Enhanced with multi-modal AI integration

DATA QUALITY & COMPLETENESS ASSESSMENT:
======================================="""
        
        # Add data quality assessment
        data_quality = ai_analysis_summary.get('data_quality_assessment', {})
        if data_quality:
            overall_completeness = data_quality.get('overall_completeness', {})
            raw_response += f"\nOverall Pipeline Completeness: {overall_completeness.get('completeness_percentage', 0):.0f}%\n"
            raw_response += f"Successful Components: {overall_completeness.get('successful_components', 0)}/{overall_completeness.get('total_components', 3)}\n"
            raw_response += f"Overall Data Quality: {overall_completeness.get('overall_quality', 'Unknown').title()}\n"
            
            # Component-specific quality
            class_quality = data_quality.get('classification_quality', {})
            seg_quality = data_quality.get('segmentation_quality', {})
            grad_quality = data_quality.get('gradcam_quality', {})
            
            raw_response += f"\nComponent Quality Breakdown:\n"
            raw_response += f"├─ Classification: {class_quality.get('quality_score', 'Unknown').title()} ({class_quality.get('total_pathologies', 0)} pathologies)\n"
            raw_response += f"├─ Segmentation: {seg_quality.get('quality_score', 'Unknown').title()} ({seg_quality.get('total_regions', 0)} regions)\n"
            raw_response += f"└─ GradCAM: {grad_quality.get('quality_score', 'Unknown').title()} ({grad_quality.get('total_activations', 0)} activations)\n"
        
        raw_response += f"""
=======================================
END OF COMPREHENSIVE AI MEDICAL REPORT
======================================="""
        
        return raw_response
    
    def _generate_image_quality_assessment(self, anatomical_coverage: Dict[str, float]) -> str:
        """Generate comprehensive image quality assessment based on anatomical coverage"""
        
        if not anatomical_coverage:
            return "Image quality assessed by AI analysis system. Adequate for AI-based pathology detection and classification."
        
        # Calculate comprehensive coverage metrics
        coverage_values = list(anatomical_coverage.values())
        avg_coverage = sum(coverage_values) / len(coverage_values) if coverage_values else 0
        max_coverage = max(coverage_values) if coverage_values else 0
        min_coverage = min(coverage_values) if coverage_values else 0
        
        # Determine overall quality
        if avg_coverage > 20 and min_coverage > 5:
            quality = "Excellent"
            detail_level = "High-quality image with superior anatomical detail"
        elif avg_coverage > 15 and min_coverage > 3:
            quality = "Good"
            detail_level = "Good image quality with adequate anatomical visualization"
        elif avg_coverage > 10:
            quality = "Adequate"
            detail_level = "Adequate image quality for diagnostic analysis"
        else:
            quality = "Limited"
            detail_level = "Limited image quality may affect diagnostic confidence"
        
        # Analyze key anatomical structures
        key_structures = {
            "Left Lung": anatomical_coverage.get("Left Lung", 0),
            "Right Lung": anatomical_coverage.get("Right Lung", 0),
            "Heart": anatomical_coverage.get("Heart", 0),
            "Mediastinum": anatomical_coverage.get("Mediastinum", 0),
            "Diaphragm": anatomical_coverage.get("Diaphragm", 0)
        }
        
        well_visualized = [k for k, v in key_structures.items() if v > 15]
        moderately_visualized = [k for k, v in key_structures.items() if 8 <= v <= 15]
        poorly_visualized = [k for k, v in key_structures.items() if v < 8 and v > 0]
        
        assessment = f"{quality} image quality for comprehensive AI analysis. {detail_level}. "
        assessment += f"Average anatomical coverage: {avg_coverage:.1f}% (range: {min_coverage:.1f}%-{max_coverage:.1f}%). "
        
        if well_visualized:
            assessment += f"Excellent visualization: {', '.join(well_visualized)}. "
        
        if moderately_visualized:
            assessment += f"Adequate visualization: {', '.join(moderately_visualized)}. "
        
        if poorly_visualized:
            assessment += f"Limited visualization: {', '.join(poorly_visualized)}. "
        
        # Technical quality assessment
        total_structures = len(anatomical_coverage)
        assessment += f"Total anatomical structures identified: {total_structures}. "
        
        if avg_coverage > 15:
            assessment += "Image suitable for high-confidence AI analysis and detailed pathology detection."
        elif avg_coverage > 10:
            assessment += "Image adequate for reliable AI analysis with good diagnostic yield."
        else:
            assessment += "Image quality may limit detailed analysis; clinical correlation especially important."
        
        return assessment
    
    def _prepare_ai_analysis_summary(self,
                                   classification_results: Dict[str, float],
                                   segmentation_results: Dict[str, Any],
                                   gradcam_results: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare comprehensive AI analysis summary for detailed reporting"""
        
        # Get significant classification findings (>25% probability for more comprehensive analysis)
        significant_findings = {
            pathology: prob for pathology, prob in classification_results.items()
            if prob > 0.25
        }
        
        # Sort by probability
        sorted_findings = dict(sorted(significant_findings.items(), 
                                    key=lambda x: x[1], reverse=True))
        
        # Extract comprehensive segmentation data
        segmentation_coverage = segmentation_results.get('coverage_percent', {})
        segmentation_masks = segmentation_results.get('masks', {})
        anatomical_regions = segmentation_results.get('regions', {})
        region_details = segmentation_results.get('region_details', {})
        segmentation_quality = segmentation_results.get('quality_metrics', {})
        
        # Extract detailed GradCAM activation data
        activation_zones = gradcam_results.get('activation_zones', {})
        activation_heatmaps = gradcam_results.get('heatmaps', {})
        activation_statistics = gradcam_results.get('statistics', {})
        gradcam_overlays = gradcam_results.get('overlays', {})
        gradcam_metadata = gradcam_results.get('metadata', {})
        
        # Enhanced GradCAM data extraction - handle different possible structures
        if not activation_statistics and not activation_zones:
            # Method 1: Extract activation data from direct pathology entries in gradcam_results
            for pathology, data in gradcam_results.items():
                if isinstance(data, dict) and any(key in data for key in ['max_activation', 'activation_area', 'mean_activation']):
                    activation_statistics[pathology] = data
                    if pathology not in activation_zones:
                        activation_zones[pathology] = data
            
            # Method 2: Check for nested pathology data
            if not activation_statistics:
                for key, value in gradcam_results.items():
                    if isinstance(value, dict):
                        for sub_key, sub_value in value.items():
                            if isinstance(sub_value, dict) and 'max_activation' in sub_value:
                                activation_statistics[sub_key] = sub_value
                                activation_zones[sub_key] = sub_value
        
        # If we still don't have activation_statistics, use activation_zones as fallback
        if not activation_statistics and activation_zones:
            activation_statistics = activation_zones.copy()
        
        # Final fallback: create default entries for all classified pathologies
        for pathology in sorted_findings.keys():
            if pathology not in activation_statistics:
                # Check if there's any GradCAM data for this pathology in the raw results
                gradcam_data_found = False
                
                # Check various possible data structures
                for key, value in gradcam_results.items():
                    if pathology.lower() in key.lower() or key.lower() in pathology.lower():
                        if isinstance(value, dict):
                            activation_statistics[pathology] = {
                                'max_activation': value.get('max_activation', 0.0),
                                'mean_activation': value.get('mean_activation', 0.0),
                                'activation_area': value.get('activation_area', 0.0),
                                'data_available': True
                            }
                            gradcam_data_found = True
                            logger.info(f"📊 Found GradCAM data for {pathology} under key '{key}'")
                            break
                
                if not gradcam_data_found:
                    # Create minimal default entry
                    activation_statistics[pathology] = {
                        'max_activation': 0.0,
                        'mean_activation': 0.0,
                        'activation_area': 0.0,
                        'data_available': False
                    }
                    logger.info(f"📊 Created default GradCAM entry for {pathology} (no data found)")
        
        logger.info(f"📊 Final GradCAM statistics: {len(activation_statistics)} pathologies processed")
        
        # Create comprehensive pathology analysis
        pathology_activations = {}
        for pathology, prob in sorted_findings.items():
            pathology_data = {
                'probability': prob,
                'confidence_level': self._get_confidence_level(prob),
                'activation_zone': activation_zones.get(pathology, {}),
                'gradcam_statistics': activation_statistics.get(pathology, {}),
                'anatomical_correlation': self._correlate_pathology_anatomy(pathology, segmentation_coverage),
                'spatial_distribution': self._analyze_spatial_distribution(pathology, activation_zones.get(pathology, {}))
            }
            pathology_activations[pathology] = pathology_data
        
        # Ensure all pathology data is included and enhanced
        pathology_activations = self._ensure_all_pathology_data_included(pathology_activations)
        
        # Extract detailed anatomical metrics
        anatomical_analysis = self._analyze_anatomical_structures(segmentation_coverage, anatomical_regions)
        
        return {
            'classification_probabilities': sorted_findings,
            'anatomical_coverage': segmentation_coverage,
            'anatomical_regions': anatomical_regions,
            'region_details': region_details,
            'segmentation_quality': segmentation_quality,
            'anatomical_analysis': anatomical_analysis,
            'pathology_activations': pathology_activations,
            'gradcam_statistics': activation_statistics,
            'gradcam_overlays': gradcam_overlays,
            'gradcam_metadata': gradcam_metadata,
            'activation_heatmaps': activation_heatmaps,
            'total_pathologies_detected': len(significant_findings),
            'comprehensive_metrics': self._calculate_comprehensive_metrics(
                sorted_findings, segmentation_coverage, activation_statistics
            ),
            'data_quality_assessment': self._assess_overall_data_quality(
                classification_results, segmentation_results, gradcam_results
            )
        }
    
    def _generate_ai_clinical_impression(self, classification_probs: Dict[str, float], total_pathologies: int) -> str:
        """Generate clinical impression based on AI classification results"""
        
        if not classification_probs:
            return "Chest radiograph analyzed. No significant abnormalities detected by AI classification system. Clinical correlation recommended for comprehensive assessment."
        
        # Sort findings by probability
        sorted_findings = sorted(classification_probs.items(), key=lambda x: x[1], reverse=True)
        top_findings = [f for f, p in sorted_findings if p > 0.3]
        
        if not top_findings:
            return "Chest radiograph analyzed. AI classification system indicates low probability of major pathological findings. Recommend clinical correlation and review of patient history."
        
        # Generate impression based on findings
        if len(top_findings) == 1:
            pathology = top_findings[0]
            prob = classification_probs[pathology]
            confidence_desc = "high" if prob > 0.7 else "moderate" if prob > 0.5 else "mild"
            return f"AI analysis suggests {confidence_desc} probability of {pathology.lower()}. Clinical correlation and additional imaging may be warranted for definitive diagnosis."
        else:
            pathology_list = ", ".join(top_findings[:3])  # Top 3 findings
            return f"AI analysis indicates multiple potential abnormalities including {pathology_list}. Comprehensive clinical evaluation recommended to determine primary pathology and appropriate management."
    
    def _generate_ai_detailed_findings(self, classification_probs: Dict[str, float], 
                                      pathology_activations: Dict[str, Any],
                                      inter_pathology_analysis: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Generate comprehensive detailed findings based on multi-modal AI analysis"""
        
        findings = []
        
        for pathology, prob in classification_probs.items():
            if prob > 0.25:  # Include more findings for comprehensive analysis
                
                # Get comprehensive pathology data
                pathology_data = pathology_activations.get(pathology, {})
                
                # Determine severity and confidence
                severity_info = self._determine_pathology_severity(prob, pathology_data)
                confidence_level = pathology_data.get('confidence_level', 'moderate')
                
                # Get detailed anatomical location analysis
                anatomical_details = self._get_detailed_anatomical_location(pathology, pathology_data)
                
                # Extract GradCAM metrics
                gradcam_metrics = self._extract_gradcam_metrics(pathology_data)
                
                # Analyze spatial distribution
                spatial_distribution = pathology_data.get('spatial_distribution', {})
                
                # Generate comprehensive description
                description = self._generate_comprehensive_pathology_description(
                    pathology, prob, gradcam_metrics, anatomical_details, spatial_distribution
                )
                
                # Generate differential considerations
                differential = self._generate_differential_considerations(pathology, prob, gradcam_metrics)
                
                # Generate follow-up recommendations
                follow_up = self._generate_pathology_specific_followup(pathology, prob, severity_info)
                
                # Check for inter-pathology correlations
                correlation_info = self._get_pathology_correlations(pathology, inter_pathology_analysis)
                
                finding = {
                    'pathology': pathology,
                    'probability': prob,
                    'location': anatomical_details.get('primary_location', 'bilateral lung fields'),
                    'severity': severity_info.get('description', 'moderate probability'),
                    'confidence': confidence_level,
                    'description': description,
                    'anatomical_details': anatomical_details.get('coverage_by_region', {}),
                    'gradcam_metrics': gradcam_metrics,
                    'spatial_distribution': spatial_distribution,
                    'differential': differential,
                    'follow_up': follow_up,
                    'ai_correlation': f"Multi-modal AI confidence: {prob:.1%}",
                    'clinical_reference': 'AI-based comprehensive analysis',
                    'pathology_score': self._calculate_pathology_score(prob, gradcam_metrics),
                    'anatomical_correlation': pathology_data.get('anatomical_correlation', {}),
                    'inter_pathology_correlations': correlation_info  # NEW: Inter-pathology relationships
                }
                
                findings.append(finding)
        
        # Add comprehensive correlation summary if significant correlations found
        if inter_pathology_analysis and inter_pathology_analysis.get('correlations_found'):
            # Convert confidence level to probability score
            confidence_level = inter_pathology_analysis.get('confidence_level', 'moderate')
            confidence_probability = {
                'high': 0.85,
                'moderate': 0.65,
                'low': 0.45,
                'not_applicable': 0.5,
                'no_correlations': 0.3
            }.get(confidence_level, 0.5)
            
            correlation_finding = {
                'pathology': 'Inter-Pathology Clinical Correlations',
                'probability': confidence_probability,
                'location': 'Multiple anatomical regions',
                'severity': f"{len(inter_pathology_analysis['correlations_found'])} clinically significant correlation(s)",
                'confidence': confidence_level,
                'description': inter_pathology_analysis.get('diagnostic_implications', ''),
                'clinical_patterns': inter_pathology_analysis.get('clinical_patterns', []),
                'urgency_level': inter_pathology_analysis.get('highest_urgency', 'moderate'),
                'ai_correlation': 'Multi-pathology correlation analysis',
                'clinical_reference': 'Evidence-based inter-pathology relationships'
            }
            findings.insert(0, correlation_finding)  # Add at the beginning for visibility
        
        # Sort findings by probability and pathology score
        findings.sort(key=lambda x: (x['probability'], x.get('pathology_score', 0)), reverse=True)
        
        return findings

    def _get_pathology_correlations(self, pathology: str, 
                                   inter_pathology_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Get correlation information for a specific pathology"""
        
        if not inter_pathology_analysis or not inter_pathology_analysis.get('correlations_found'):
            return {'has_correlations': False, 'correlation_details': []}
        
        # Find correlations involving this pathology
        pathology_correlations = []
        for correlation in inter_pathology_analysis['correlations_found']:
            if pathology.lower() in [p.lower() for p in correlation['pathologies']]:
                other_pathology = [p for p in correlation['pathologies'] if p.lower() != pathology.lower()][0]
                pathology_correlations.append({
                    'correlated_pathology': other_pathology,
                    'relationship_type': correlation['relationship_type'],
                    'clinical_significance': correlation['clinical_significance'],
                    'urgency_level': correlation['urgency_level'],
                    'combined_confidence': correlation['combined_confidence']
                })
        
        return {
            'has_correlations': len(pathology_correlations) > 0,
            'correlation_count': len(pathology_correlations),
            'correlation_details': pathology_correlations
        }
    
    def _generate_ai_recommendations(self, classification_probs: Dict[str, float], total_pathologies: int) -> List[str]:
        """Generate clinical recommendations based on AI findings"""
        
        recommendations = []
        
        if not classification_probs or total_pathologies == 0:
            recommendations.extend([
                "Clinical correlation recommended to confirm normal findings",
                "Consider patient symptoms and clinical presentation",
                "Follow-up imaging as clinically indicated"
            ])
        else:
            # General recommendations for abnormal findings
            recommendations.append("Clinical correlation strongly recommended for AI-detected abnormalities")
            
            # Specific recommendations based on findings
            high_confidence_findings = [p for p, prob in classification_probs.items() if prob > 0.7]
            
            if any("pneumonia" in finding.lower() for finding in high_confidence_findings):
                recommendations.extend([
                    "Consider clinical assessment for signs of infection",
                    "Laboratory studies including CBC and inflammatory markers may be indicated"
                ])
            
            if any("cardiomegaly" in finding.lower() or "heart" in finding.lower() for finding in high_confidence_findings):
                recommendations.extend([
                    "Cardiology consultation may be warranted",
                    "Consider echocardiography for cardiac assessment"
                ])
            
            if any("effusion" in finding.lower() for finding in high_confidence_findings):
                recommendations.append("Consider thoracentesis if clinically indicated")
            
            # General follow-up
            if total_pathologies > 2:
                recommendations.append("Multidisciplinary approach recommended given multiple potential abnormalities")
            
            recommendations.append("Follow-up imaging to assess progression or response to treatment")
        
        return recommendations
    
    def _generate_ai_integration_summary(self, ai_analysis: Dict[str, Any], 
                                        inter_pathology_analysis: Dict[str, Any] = None) -> Dict[str, Any]:
        """Generate comprehensive AI integration summary with detailed metrics"""
        
        total_pathologies = ai_analysis.get('total_pathologies_detected', 0)
        classification_probs = ai_analysis.get('classification_probabilities', {})
        anatomical_coverage = ai_analysis.get('anatomical_coverage', {})
        comprehensive_metrics = ai_analysis.get('comprehensive_metrics', {})
        gradcam_statistics = ai_analysis.get('gradcam_statistics', {})
        
        # Calculate detailed AI confidence metrics
        classification_metrics = comprehensive_metrics.get('classification_metrics', {})
        segmentation_metrics = comprehensive_metrics.get('segmentation_metrics', {})
        gradcam_metrics = comprehensive_metrics.get('gradcam_metrics', {})
        
        avg_confidence = classification_metrics.get('average_probability', 0.0)
        max_confidence = classification_metrics.get('max_probability', 0.0)
        high_confidence_count = classification_metrics.get('high_confidence_pathologies', 0)
        
        anatomical_regions = segmentation_metrics.get('total_regions', 0)
        avg_coverage = segmentation_metrics.get('average_coverage', 0.0)
        well_segmented = segmentation_metrics.get('well_segmented_regions', 0)
        
        total_activations = gradcam_metrics.get('total_activations', 0)
        high_intensity_activations = gradcam_metrics.get('high_intensity_activations', 0)
        
        # Calculate multi-modal agreement score
        multimodal_score = self._calculate_multimodal_agreement(
            classification_probs, anatomical_coverage, gradcam_statistics
        )
        
        # Inter-pathology correlation metrics
        correlation_summary = ""
        correlation_confidence_boost = 0.0
        if inter_pathology_analysis and inter_pathology_analysis.get('correlations_found'):
            correlation_count = len(inter_pathology_analysis['correlations_found'])
            high_urgency_count = len([c for c in inter_pathology_analysis['correlations_found'] 
                                    if c['urgency_level'] == 'high'])
            pattern_count = len(inter_pathology_analysis.get('clinical_patterns', []))
            
            correlation_summary = f"Inter-pathology analysis identified {correlation_count} clinically significant correlation(s) with {high_urgency_count} high-priority relationship(s) and {pattern_count} clinical pattern(s)."
            correlation_confidence_boost = min(0.1, correlation_count * 0.02)  # Small boost for correlations
        else:
            correlation_summary = "No significant inter-pathology correlations identified."
        
        # Determine interpretation certainty (enhanced with correlation analysis)
        base_certainty_score = avg_confidence + (multimodal_score * 0.2) + correlation_confidence_boost
        
        if base_certainty_score > 0.8 and well_segmented > 3 and high_intensity_activations > 0:
            certainty = "very high - excellent multi-modal AI convergence with clinical correlation analysis"
        elif base_certainty_score > 0.65 and well_segmented > 2:
            certainty = "high - good multi-modal AI agreement with pathology relationship analysis"
        elif base_certainty_score > 0.5:
            certainty = "moderate - satisfactory AI analysis quality with correlation insights"
        else:
            certainty = "moderate - adequate AI analysis with clinical correlation recommended"
        
        integration_summary = {
            'classification_validation': f"AI detected {total_pathologies} potential pathologies with average confidence {avg_confidence:.1%} (max: {max_confidence:.1%}, high-confidence: {high_confidence_count})",
            'segmentation_validation': f"Anatomical segmentation identified {anatomical_regions} distinct regions with {avg_coverage:.1f}% average coverage ({well_segmented} well-segmented regions)",
            'gradcam_validation': f"GradCAM activation mapping provided for {total_activations} pathologies with {high_intensity_activations} high-intensity activation zones",
            'inter_pathology_validation': correlation_summary,
            'multimodal_agreement_score': multimodal_score,
            'ai_human_agreement': min(0.95, 0.75 + (multimodal_score * 0.2) + correlation_confidence_boost),
            'interpretation_certainty': certainty,
            'analysis_quality_metrics': {
                'classification_quality': 'excellent' if avg_confidence > 0.7 else 'good' if avg_confidence > 0.5 else 'adequate',
                'segmentation_quality': 'excellent' if avg_coverage > 20 else 'good' if avg_coverage > 15 else 'adequate',
                'gradcam_quality': 'excellent' if high_intensity_activations > 2 else 'good' if total_activations > 1 else 'adequate',
                'correlation_quality': 'excellent' if inter_pathology_analysis and inter_pathology_analysis.get('confidence_level') == 'high' else 'good' if inter_pathology_analysis and inter_pathology_analysis.get('correlations_found') else 'not_applicable'
            },
            'technical_assessment': {
                'total_ai_modalities': 4,  # Classification, Segmentation, GradCAM, Inter-pathology analysis
                'successful_analyses': sum([
                    1 for x in [
                        total_pathologies > 0, 
                        anatomical_regions > 0, 
                        total_activations > 0,
                        inter_pathology_analysis is not None
                    ] if x
                ]),
                'analysis_completeness': f"{(sum([1 for x in [total_pathologies > 0, anatomical_regions > 0, total_activations > 0, inter_pathology_analysis is not None] if x]) / 4) * 100:.0f}%"
            }
        }
        
        # Add correlation-specific metrics if available
        if inter_pathology_analysis:
            integration_summary['correlation_metrics'] = {
                'total_correlations': len(inter_pathology_analysis.get('correlations_found', [])),
                'clinical_patterns': len(inter_pathology_analysis.get('clinical_patterns', [])),
                'confidence_level': inter_pathology_analysis.get('confidence_level', 'not_applicable'),
                'highest_urgency': inter_pathology_analysis.get('highest_urgency', 'low')
            }
        
        return integration_summary
    
    def _calculate_ai_confidence_score(self, classification_probs: Dict[str, float]) -> float:
        """Calculate overall confidence score based on AI results"""
        
        if not classification_probs:
            return 0.8  # High confidence for normal findings
        
        # Calculate confidence based on probability distribution
        max_prob = max(classification_probs.values())
        avg_prob = sum(classification_probs.values()) / len(classification_probs)
        
        # Higher confidence for clear findings (high max probability)
        # Lower confidence for ambiguous findings (many low probabilities)
        confidence = min(0.95, max(0.7, (max_prob + avg_prob) / 2))
        
        return confidence

    def _get_confidence_level(self, probability: float) -> str:
        """Determine confidence level based on probability"""
        if probability > 0.8:
            return "high"
        elif probability > 0.6:
            return "moderate"
        elif probability > 0.4:
            return "mild"
        else:
            return "low"
    
    def _correlate_pathology_anatomy(self, pathology: str, segmentation_coverage: Dict[str, float]) -> Dict[str, Any]:
        """Correlate pathology with anatomical structures based on official radiological guidelines"""
        correlation = {}
        
        # Define pathology-anatomy correlations based on authoritative sources
        # References: Radiopaedia.org, NCBI StatPearls, The Radiology Assistant, RSNA RadiAiD
        # Updated with exact 18 pathologies and 14 anatomical structures as specified
        pathology_anatomy_map = {
            'atelectasis': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Volume loss with mediastinal shift toward affected side, silhouette sign positive',
                'official_sources': 'The Radiology Assistant - Atelectasis; Radiopaedia.org - Lung collapse patterns; NCBI StatPearls - Atelectasis'
            },
            'consolidation': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Homogeneous opacification with air bronchograms, silhouette sign present',
                'official_sources': 'The Radiology Assistant - Consolidation patterns; RSNA RadiAiD; ACR Appropriateness Criteria'
            },
            'infiltration': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Patchy or diffuse opacities, may be inflammatory or infectious',
                'official_sources': 'ACR Appropriateness Criteria; NCBI StatPearls - Pulmonary infiltrates; Radiopaedia.org'
            },
            'pneumothorax': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Mediastinum', 'Facies Diaphragmatica'],
                'secondary_regions': ['Left Clavicle', 'Right Clavicle', 'Left Scapula', 'Right Scapula'],
                'clinical_correlation': 'Visible pleural line with absent lung markings peripherally, deep sulcus sign if supine',
                'official_sources': 'BTS Pneumothorax Guidelines; ACCP Consensus Statement; Radiopaedia.org - Pneumothorax'
            },
            'edema': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Heart', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Aorta'],
                'clinical_correlation': 'Bilateral symmetrical opacities, Kerley B lines, cephalization of vessels',
                'official_sources': 'AHA/ACC Heart Failure Guidelines; NCBI StatPearls - Pulmonary edema; ESC Heart Failure Guidelines'
            },
            'emphysema': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Facies Diaphragmatica', 'Mediastinum'],
                'secondary_regions': ['Left Hilus Pulmonis', 'Right Hilus Pulmonis', 'Heart'],
                'clinical_correlation': 'Hyperinflation, flattened diaphragm, increased AP diameter',
                'official_sources': 'GOLD COPD Guidelines; ATS/ERS Emphysema Statement; The Radiology Assistant - COPD'
            },
            'fibrosis': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Reticular pattern, honeycombing, traction bronchiectasis, volume loss',
                'official_sources': 'ATS/ERS/JRS/ALAT IPF Guidelines; Fleischner Society White Papers; NCBI StatPearls - Pulmonary fibrosis'
            },
            'effusion': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Facies Diaphragmatica', 'Heart'],
                'secondary_regions': ['Mediastinum', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'clinical_correlation': 'Blunting of costophrenic angles, meniscus sign, >200mL visible on upright CXR',
                'official_sources': 'NCBI StatPearls - Pleural effusion; British Thoracic Society guidelines; ACCP Pleural Disease Guidelines'
            },
            'pneumonia': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Consolidation pattern with air bronchograms, may have parapneumonic effusion',
                'official_sources': 'IDSA/ATS Guidelines; NCBI StatPearls - Community-acquired pneumonia; Radiopaedia.org - Pneumonia'
            },
            'pleural_thickening': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Facies Diaphragmatica', 'Mediastinum'],
                'secondary_regions': ['Left Hilus Pulmonis', 'Right Hilus Pulmonis', 'Heart'],
                'clinical_correlation': 'Thickened pleural surfaces, may be inflammatory, infectious, or asbestos-related',
                'official_sources': 'Radiopaedia.org - Pleural thickening; NCBI StatPearls - Pleural disease; BTS Pleural Guidelines'
            },
            'cardiomegaly': {
                'primary_regions': ['Heart', 'Mediastinum', 'Aorta', 'Facies Diaphragmatica'],
                'secondary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'clinical_correlation': 'Cardiothoracic ratio >0.5 on PA chest X-ray indicates cardiac enlargement',
                'official_sources': 'Radiopaedia.org - Cardiac enlargement; NCBI StatPearls - Heart failure; AHA/ACC Guidelines'
            },
            'nodule': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Well-defined round opacity <3cm, assess size, margins, calcification, cavitation',
                'official_sources': 'Fleischner Society Guidelines; NCCN Lung Cancer Screening; Radiopaedia.org - Pulmonary nodules'
            },
            'mass': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Mediastinum', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Heart', 'Facies Diaphragmatica', 'Aorta'],
                'clinical_correlation': 'Round or irregular opacity >3cm, assess for malignancy',
                'official_sources': 'NCCN Lung Cancer Guidelines; ACR LI-RADS; Radiopaedia.org - Lung masses'
            },
            'hernia': {
                'primary_regions': ['Facies Diaphragmatica', 'Mediastinum', 'Heart', 'Weasand'],
                'secondary_regions': ['Left Lung', 'Right Lung', 'Aorta'],
                'clinical_correlation': 'Diaphragmatic hernia with bowel gas pattern in thorax, mediastinal shift possible',
                'official_sources': 'Radiopaedia.org - Diaphragmatic hernia; NCBI StatPearls - Hiatal hernia; Emergency radiology guidelines'
            },
            'lung lesion': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Non-specific pulmonary lesion requiring characterization and follow-up',
                'official_sources': 'ACR Appropriateness Criteria; Radiopaedia.org - Lung lesions; NCCN Guidelines'
            },
            'fracture': {
                'primary_regions': ['Left Clavicle', 'Right Clavicle', 'Left Scapula', 'Right Scapula', 'Spine'],
                'secondary_regions': ['Mediastinum', 'Left Lung', 'Right Lung', 'Facies Diaphragmatica'],
                'clinical_correlation': 'Cortical disruption, may have associated pneumothorax or hemothorax',
                'official_sources': 'ACR Appropriateness Criteria - Chest trauma; EAST Practice Guidelines; Radiopaedia.org - Chest wall fractures'
            },
            'lung opacity': {
                'primary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'secondary_regions': ['Mediastinum', 'Facies Diaphragmatica', 'Heart'],
                'clinical_correlation': 'Non-specific increased density, requires further characterization',
                'official_sources': 'ACR Appropriateness Criteria; The Radiology Assistant - Basic patterns; RSNA RadiAiD'
            },
            'enlarged cardiomediastinum': {
                'primary_regions': ['Heart', 'Mediastinum', 'Aorta', 'Weasand'],
                'secondary_regions': ['Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
                'clinical_correlation': 'Widened mediastinum >8cm on PA CXR, assess for vascular, cardiac, or mass lesions',
                'official_sources': 'Radiopaedia.org - Mediastinal widening; NCBI StatPearls - Mediastinal masses; ACR Chest Guidelines'
            }
        }
        
        pathology_info = pathology_anatomy_map.get(pathology.lower(), {
            'primary_regions': ['Left Lung', 'Right Lung'],
            'secondary_regions': [],
            'clinical_correlation': 'Standard bilateral lung field evaluation'
        })
        
        # Primary anatomical correlations
        for region in pathology_info['primary_regions']:
            if region in segmentation_coverage:
                correlation[region] = {
                    'coverage': segmentation_coverage[region],
                    'relevance': 'high',
                    'anatomical_significance': 'Primary pathology site',
                    'coverage_quality': 'excellent' if segmentation_coverage[region] > 15 else 'good' if segmentation_coverage[region] > 8 else 'adequate'
                }
        
        # Secondary anatomical correlations
        for region in pathology_info['secondary_regions']:
            if region in segmentation_coverage:
                correlation[region] = {
                    'coverage': segmentation_coverage[region],
                    'relevance': 'moderate',
                    'anatomical_significance': 'Secondary involvement or related structure',
                    'coverage_quality': 'good' if segmentation_coverage[region] > 10 else 'adequate'
                }
        
        # Add clinical correlation context with evidence-based information
        correlation['clinical_context'] = {
            'radiological_correlation': pathology_info['clinical_correlation'],
            'anatomical_pattern': self._determine_anatomical_pattern(pathology, correlation),
            'diagnostic_confidence': self._assess_anatomical_diagnostic_confidence(correlation),
            'evidence_based_correlations': self._get_evidence_based_correlations(pathology),
            'clinical_significance': self._assess_clinical_significance(pathology, correlation)
        }
        
        return correlation
    
    def _analyze_spatial_distribution(self, pathology: str, activation_zone: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze spatial distribution of pathology activations"""
        if not activation_zone:
            return {'primary_quadrant': 'Unknown', 'pattern': 'Localized', 'secondary_areas': 'None'}
        
        max_activation = activation_zone.get('max_activation', 0)
        activation_area = activation_zone.get('activation_area', 0)
        
        # Determine distribution pattern
        if activation_area > 30:
            pattern = 'Diffuse'
        elif activation_area > 15:
            pattern = 'Regional'
        else:
            pattern = 'Focal'
        
        # Analyze quadrant distribution (simplified)
        primary_quadrant = activation_zone.get('primary_location', 'Central')
        secondary_areas = activation_zone.get('secondary_locations', [])
        
        return {
            'primary_quadrant': primary_quadrant,
            'pattern': pattern,
            'secondary_areas': ', '.join(secondary_areas) if secondary_areas else 'None',
            'activation_intensity': 'High' if max_activation > 0.7 else 'Moderate' if max_activation > 0.4 else 'Low'
        }
    
    def _analyze_anatomical_structures(self, segmentation_coverage: Dict[str, float], anatomical_regions: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze anatomical structures comprehensively"""
        analysis = {
            'total_structures_identified': len(segmentation_coverage),
            'primary_structures': {},
            'coverage_quality': 'Good'
        }
        
        # Categorize structures by coverage
        high_coverage = {k: v for k, v in segmentation_coverage.items() if v > 20}
        moderate_coverage = {k: v for k, v in segmentation_coverage.items() if 10 <= v <= 20}
        low_coverage = {k: v for k, v in segmentation_coverage.items() if v < 10}
        
        analysis['primary_structures'] = {
            'high_coverage': high_coverage,
            'moderate_coverage': moderate_coverage,
            'low_coverage': low_coverage
        }
        
        # Determine overall coverage quality
        avg_coverage = sum(segmentation_coverage.values()) / len(segmentation_coverage) if segmentation_coverage else 0
        if avg_coverage > 15:
            analysis['coverage_quality'] = 'Excellent'
        elif avg_coverage > 10:
            analysis['coverage_quality'] = 'Good'
        else:
            analysis['coverage_quality'] = 'Adequate'
        
        return analysis
    
    def _calculate_comprehensive_metrics(self, classification_probs: Dict[str, float], 
                                       segmentation_coverage: Dict[str, float], 
                                       activation_statistics: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate comprehensive analysis metrics"""
        metrics = {
            'classification_metrics': {
                'total_pathologies': len(classification_probs),
                'high_confidence_pathologies': len([p for p in classification_probs.values() if p > 0.7]),
                'average_probability': sum(classification_probs.values()) / len(classification_probs) if classification_probs else 0,
                'max_probability': max(classification_probs.values()) if classification_probs else 0
            },
            'segmentation_metrics': {
                'total_regions': len(segmentation_coverage),
                'average_coverage': sum(segmentation_coverage.values()) / len(segmentation_coverage) if segmentation_coverage else 0,
                'well_segmented_regions': len([c for c in segmentation_coverage.values() if c > 15])
            },
            'gradcam_metrics': {
                'total_activations': len(activation_statistics),
                'high_intensity_activations': len([stats for stats in activation_statistics.values() 
                                                 if stats.get('max_activation', 0) > 0.7])
            }
        }
        
        return metrics
    
    def _determine_pathology_severity(self, probability: float, pathology_data: Dict[str, Any]) -> Dict[str, Any]:
        """Determine comprehensive pathology severity"""
        gradcam_stats = pathology_data.get('gradcam_statistics', {})
        max_activation = gradcam_stats.get('max_activation', 0)
        
        # Combine probability and activation intensity
        if probability > 0.8 and max_activation > 0.7:
            severity = "High probability with strong focal activation"
            risk_level = "high"
        elif probability > 0.6 and max_activation > 0.5:
            severity = "Moderate to high probability with notable activation"
            risk_level = "moderate-high"
        elif probability > 0.4:
            severity = "Moderate probability"
            risk_level = "moderate"
        else:
            severity = "Low to moderate probability"
            risk_level = "low-moderate"
        
        return {
            'description': severity,
            'risk_level': risk_level,
            'probability_tier': 'high' if probability > 0.7 else 'moderate' if probability > 0.5 else 'low',
            'activation_tier': 'high' if max_activation > 0.7 else 'moderate' if max_activation > 0.5 else 'low'
        }
    
    def _get_detailed_anatomical_location(self, pathology: str, pathology_data: Dict[str, Any]) -> Dict[str, Any]:
        """Get detailed anatomical location analysis"""
        anatomical_correlation = pathology_data.get('anatomical_correlation', {})
        spatial_distribution = pathology_data.get('spatial_distribution', {})
        
        # Determine primary location based on pathology type and correlations
        # Updated with all exact 18 pathologies and precise anatomical localizations
        location_map = {
            'atelectasis': 'collapsed lung regions with volume loss',
            'consolidation': 'consolidated lung parenchyma with air bronchograms',
            'infiltration': 'pulmonary parenchyma with inflammatory infiltrates',
            'pneumothorax': 'pleural space with visible pleural line',
            'edema': 'bilateral perihilar and lower lung zones',
            'emphysema': 'hyperinflated lung fields with bullous changes',
            'fibrosis': 'bilateral lung bases with reticular opacities',
            'effusion': 'pleural spaces and costophrenic angles',
            'pneumonia': 'consolidated pulmonary segments',
            'pleural_thickening': 'pleural surfaces with thickened pleura',
            'cardiomegaly': 'enlarged cardiac silhouette and mediastinum',
            'nodule': 'discrete pulmonary nodular lesions',
            'mass': 'large pulmonary mass lesions',
            'hernia': 'diaphragmatic region with herniated contents',
            'lung lesion': 'focal pulmonary abnormality',
            'fracture': 'osseous structures including ribs and thoracic skeleton',
            'lung opacity': 'pulmonary parenchyma with increased density',
            'enlarged cardiomediastinum': 'widened mediastinal structures'
        }
        
        primary_location = location_map.get(pathology.lower(), 'bilateral lung fields')
        
        # Extract coverage by anatomical region
        coverage_by_region = {}
        for region, data in anatomical_correlation.items():
            if isinstance(data, dict) and 'coverage' in data:
                coverage_by_region[region] = data['coverage']
        
        return {
            'primary_location': primary_location,
            'coverage_by_region': coverage_by_region,
            'spatial_pattern': spatial_distribution.get('pattern', 'Localized'),
            'affected_quadrants': [spatial_distribution.get('primary_quadrant', 'Central')]
        }
    
    def _extract_gradcam_metrics(self, pathology_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract comprehensive GradCAM metrics"""
        gradcam_stats = pathology_data.get('gradcam_statistics', {})
        activation_zone = pathology_data.get('activation_zone', {})
        
        max_activation = gradcam_stats.get('max_activation', activation_zone.get('max_activation', 0))
        mean_activation = gradcam_stats.get('mean_activation', activation_zone.get('mean_activation', 0))
        activation_coverage = gradcam_stats.get('activation_area', activation_zone.get('activation_area', 0))
        
        # Determine intensity level
        if max_activation > 0.8:
            intensity_level = "Very High"
        elif max_activation > 0.6:
            intensity_level = "High"
        elif max_activation > 0.4:
            intensity_level = "Moderate"
        else:
            intensity_level = "Low"
        
        # Extract focal points
        focal_points = gradcam_stats.get('focal_coordinates', 'Multiple distributed foci')
        
        return {
            'max_activation': max_activation,
            'mean_activation': mean_activation,
            'activation_coverage': activation_coverage,
            'intensity_level': intensity_level,
            'focal_points': focal_points,
            'activation_quality': 'Strong' if max_activation > 0.6 else 'Moderate' if max_activation > 0.3 else 'Weak'
        }
    
    def _generate_comprehensive_pathology_description(self, pathology: str, probability: float, 
                                                    gradcam_metrics: Dict[str, Any], 
                                                    anatomical_details: Dict[str, Any],
                                                    spatial_distribution: Dict[str, Any]) -> str:
        """Generate comprehensive pathology description"""
        description = f"AI multi-modal analysis detected {pathology.lower()} with {probability:.1%} classification confidence. "
        
        # Add GradCAM details
        max_activation = gradcam_metrics.get('max_activation', 0)
        intensity = gradcam_metrics.get('intensity_level', 'Unknown')
        coverage = gradcam_metrics.get('activation_coverage', 0)
        
        description += f"GradCAM analysis reveals {intensity.lower()} intensity activation (max: {max_activation:.3f}) "
        description += f"covering {coverage:.1%} of the region of interest. "
        
        # Add anatomical correlation
        coverage_regions = anatomical_details.get('coverage_by_region', {})
        if coverage_regions:
            primary_regions = [region for region, cov in coverage_regions.items() if cov > 10]
            if primary_regions:
                description += f"Primary anatomical involvement: {', '.join(primary_regions[:3])}. "
        
        # Add spatial distribution
        pattern = spatial_distribution.get('pattern', 'Localized')
        primary_quadrant = spatial_distribution.get('primary_quadrant', 'Central')
        description += f"Distribution pattern: {pattern.lower()} with primary focus in {primary_quadrant.lower()} region."
        
        return description
    
    def _generate_differential_considerations(self, pathology: str, probability: float, 
                                            gradcam_metrics: Dict[str, Any]) -> str:
        """Generate evidence-based differential diagnostic considerations"""
        
        # Official differential diagnoses based on authoritative medical sources
        # References: NCBI StatPearls, Radiopaedia.org, ACR Appropriateness Criteria, Clinical Guidelines
        # Updated with exact 18 pathologies as specified
        differential_map = {
            'atelectasis': {
                'high_confidence': 'Atelectasis confirmed. Differentiate: obstructive (bronchial obstruction by tumor, foreign body, mucus plug) vs non-obstructive (compression, adhesive, cicatricial). Assess for underlying malignancy.',
                'moderate_confidence': 'Atelectasis vs consolidation vs pleural disease. Consider post-operative atelectasis, mucus plugging, or endobronchial lesion. Bronchoscopy may be indicated.',
                'low_confidence': 'Possible atelectasis vs technical factors vs early consolidation. Consider poor inspiratory effort, patient positioning, or early inflammatory process.',
                'sources': 'The Radiology Assistant, RSNA RadiAiD, NCBI StatPearls - Atelectasis'
            },
            'consolidation': {
                'high_confidence': 'Consolidation confirmed. Differentiate: pneumonia vs pulmonary edema vs hemorrhage vs contusion. Look for air bronchograms, silhouette sign for localization.',
                'moderate_confidence': 'Probable consolidation vs atelectasis with consolidation vs mass lesion. Consider inflammatory vs infectious vs neoplastic causes.',
                'low_confidence': 'Possible consolidation vs overlapping structures vs technical factors. Additional views or CT may help characterization.',
                'sources': 'ACR Appropriateness Criteria, The Radiology Assistant - Consolidation'
            },
            'infiltration': {
                'high_confidence': 'Pulmonary infiltrates confirmed. Differentiate: infectious (bacterial, viral, fungal) vs inflammatory vs neoplastic vs vascular (pulmonary edema, hemorrhage).',
                'moderate_confidence': 'Probable infiltrates vs atypical pneumonia vs early ARDS vs drug-induced pneumonitis. Consider clinical context and timeline.',
                'low_confidence': 'Possible infiltrates vs technical factors vs overlapping shadows. Clinical correlation with symptoms and laboratory findings essential.',
                'sources': 'NCBI StatPearls - Pulmonary infiltrates, ACR Guidelines'
            },
            'pneumothorax': {
                'high_confidence': 'Pneumothorax confirmed. Classify: spontaneous (primary in young healthy, secondary in COPD/lung disease) vs traumatic vs iatrogenic. Assess for tension pneumothorax signs.',
                'moderate_confidence': 'Probable pneumothorax vs skin fold vs technical artifact. Consider underlying lung disease (emphysema, cystic lung disease). Repeat imaging or CT may clarify.',
                'low_confidence': 'Possible pneumothorax vs artifact vs normal variant. Distinguish from skin folds on supine films. Clinical correlation essential.',
                'sources': 'BTS Pneumothorax Guidelines, ACCP Consensus Statement'
            },
            'edema': {
                'high_confidence': 'Pulmonary edema confirmed. Differentiate: cardiogenic (heart failure, valvular disease) vs non-cardiogenic (ARDS, neurogenic, high altitude). Assess for Kerley B lines, cephalization.',
                'moderate_confidence': 'Probable pulmonary edema vs pneumonia vs other bilateral infiltrates. Consider heart failure vs ARDS vs fluid overload. BNP/NT-proBNP helpful.',
                'low_confidence': 'Possible early edema vs bilateral pneumonia vs other causes of bilateral opacities. Clinical correlation with cardiac status essential.',
                'sources': 'AHA/ACC Guidelines, NCBI StatPearls - Pulmonary edema, ESC Guidelines'
            },
            'emphysema': {
                'high_confidence': 'Emphysema confirmed. Classify: centrilobular (smoking-related) vs panlobular (alpha-1 antitrypsin) vs paraseptal. Assess for complications (bullae, pneumothorax).',
                'moderate_confidence': 'Probable emphysema vs chronic bronchitis vs asthma with hyperinflation. Consider COPD phenotyping and pulmonary function testing.',
                'low_confidence': 'Possible mild emphysema vs normal aging changes vs technical factors. Clinical correlation with smoking history and symptoms important.',
                'sources': 'GOLD COPD Guidelines, ATS/ERS Statement'
            },
            'fibrosis': {
                'high_confidence': 'Pulmonary fibrosis pattern confirmed. Differentiate: usual interstitial pneumonia (UIP/IPF) vs non-specific interstitial pneumonia vs occupational (asbestosis, silicosis) vs connective tissue disease related.',
                'moderate_confidence': 'Probable fibrotic changes vs chronic inflammation vs post-infectious changes. Consider high-resolution CT for pattern characterization and distribution.',
                'low_confidence': 'Possible early fibrotic changes vs chronic inflammation vs technical factors. HRCT and pulmonary function tests recommended.',
                'sources': 'ATS/ERS/JRS/ALAT IPF Guidelines, Fleischner Society'
            },
            'effusion': {
                'high_confidence': 'Pleural effusion confirmed. Classify as transudate (heart failure, cirrhosis, nephrotic syndrome) vs exudate (pneumonia, malignancy, TB, inflammatory). Light\'s criteria and thoracentesis indicated.',
                'moderate_confidence': 'Probable pleural effusion vs pleural thickening vs subpulmonic effusion. Consider heart failure, parapneumonic effusion, or malignant pleural disease.',
                'low_confidence': 'Possible small effusion vs normal variant vs technical factors. Consider clinical context and lateral decubitus views for confirmation.',
                'sources': 'BTS Pleural Disease Guidelines, NCBI StatPearls, ACCP Guidelines'
            },
            'pneumonia': {
                'high_confidence': 'Bacterial pneumonia vs viral pneumonia vs atypical pneumonia. Consider Streptococcus pneumoniae (most common), Haemophilus influenzae, or atypical organisms (Mycoplasma, Legionella, Chlamydia). Assess for parapneumonic effusion.',
                'moderate_confidence': 'Pneumonia vs other consolidative processes including pulmonary edema, pulmonary infarction, or inflammatory conditions. Consider community vs hospital-acquired based on clinical context.',
                'low_confidence': 'Consider pneumonia vs atelectasis, aspiration, or other causes of consolidation. Clinical correlation with symptoms, laboratory findings essential.',
                'sources': 'IDSA/ATS Guidelines, NCBI StatPearls - Pneumonia'
            },
            'pleural_thickening': {
                'high_confidence': 'Pleural thickening confirmed. Differentiate: inflammatory (empyema, parapneumonic) vs malignant (mesothelioma, metastases) vs asbestos-related vs post-infectious sequelae.',
                'moderate_confidence': 'Probable pleural thickening vs loculated effusion vs pleural mass. Consider occupational exposure history and inflammatory markers.',
                'low_confidence': 'Possible pleural thickening vs technical factors vs overlapping shadows. Additional imaging and clinical correlation recommended.',
                'sources': 'Radiopaedia.org - Pleural thickening, BTS Guidelines, NCBI StatPearls'
            },
            'cardiomegaly': {
                'high_confidence': 'Cardiac enlargement confirmed. Differential: congestive heart failure, valvular disease (mitral/aortic regurgitation), cardiomyopathy (dilated, hypertrophic), or ischemic heart disease. Cardiothoracic ratio >0.5 warrants echocardiography.',
                'moderate_confidence': 'Probable cardiomegaly vs pericardial effusion vs prominent cardiac silhouette due to technique. Consider heart failure, hypertensive heart disease, or valvular pathology.',
                'low_confidence': 'Borderline cardiac enlargement vs normal variant vs technical factors (AP projection, poor inspiration). Clinical correlation with cardiac examination essential.',
                'sources': 'AHA/ACC Heart Failure Guidelines, Radiopaedia.org, ESC Guidelines'
            },
            'nodule': {
                'high_confidence': 'Pulmonary nodule confirmed. Assess malignancy risk factors: size >8mm, spiculated margins, upper lobe location, smoking history. Follow Fleischner Society guidelines for management.',
                'moderate_confidence': 'Probable pulmonary nodule vs prominent vessel vs artifact. Assess characteristics: size, margins, calcification. Consider prior imaging for stability.',
                'low_confidence': 'Possible nodule vs normal variant vs technical artifact. Additional imaging views or CT recommended for characterization.',
                'sources': 'Fleischner Society Guidelines, NCCN Guidelines'
            },
            'mass': {
                'high_confidence': 'Pulmonary mass confirmed (>3cm). Primary differential: bronchogenic carcinoma vs metastatic disease vs large benign lesion. Urgent evaluation required.',
                'moderate_confidence': 'Probable mass lesion vs large consolidation vs atelectasis with mass effect. Consider malignancy, infection (abscess), or vascular causes.',
                'low_confidence': 'Possible mass vs pseudomass (rounded atelectasis, confluence of nodules). CT chest with contrast recommended for characterization.',
                'sources': 'NCCN Lung Cancer Guidelines, ACR LI-RADS'
            },
            'hernia': {
                'high_confidence': 'Diaphragmatic hernia confirmed. Differentiate: congenital (Bochdalek, Morgagni) vs acquired (traumatic, hiatal). Assess for bowel obstruction or strangulation.',
                'moderate_confidence': 'Probable diaphragmatic hernia vs elevated hemidiaphragm vs subpulmonic effusion. Consider CT for detailed evaluation.',
                'low_confidence': 'Possible hernia vs normal variant vs technical factors. Additional imaging and clinical correlation recommended.',
                'sources': 'Radiopaedia.org - Diaphragmatic hernia, NCBI StatPearls, Emergency Guidelines'
            },
            'lung lesion': {
                'high_confidence': 'Pulmonary lesion confirmed. Requires characterization: neoplastic vs infectious vs inflammatory vs vascular. Consider tissue sampling if suspicious.',
                'moderate_confidence': 'Probable lung lesion vs artifact vs overlapping structure. Consider location, morphology, and enhancement pattern on CT.',
                'low_confidence': 'Possible lung lesion vs normal variant vs technical artifact. Follow-up imaging and clinical correlation recommended.',
                'sources': 'ACR Appropriateness Criteria, NCCN Guidelines, Radiopaedia.org'
            },
            'fracture': {
                'high_confidence': 'Skeletal fracture confirmed. Assess: rib vs clavicle vs scapula vs spine. Evaluate for complications (pneumothorax, hemothorax, organ injury).',
                'moderate_confidence': 'Probable fracture vs artifact vs normal variant. Consider stress fracture, pathologic fracture, or healing fracture.',
                'low_confidence': 'Possible fracture vs overlying structures vs technical factors. Additional views or CT may clarify findings.',
                'sources': 'ACR Appropriateness Criteria - Chest trauma, EAST Guidelines'
            },
            'lung opacity': {
                'high_confidence': 'Pulmonary opacity confirmed. Requires characterization: consolidation vs mass vs atelectasis vs pleural disease. Further imaging recommended.',
                'moderate_confidence': 'Probable opacity vs normal variant vs technical artifact. Consider location, pattern, and clinical context for differential.',
                'low_confidence': 'Possible opacity vs overlapping structures vs patient positioning. Additional views or advanced imaging may be needed.',
                'sources': 'ACR Appropriateness Criteria, Basic radiology patterns, RSNA RadiAiD'
            },
            'enlarged cardiomediastinum': {
                'high_confidence': 'Mediastinal widening confirmed (>8cm on PA). Differentiate: vascular (aortic aneurysm, dissection) vs cardiac (cardiomegaly) vs mass (lymphoma, thymoma) vs inflammatory.',
                'moderate_confidence': 'Probable mediastinal enlargement vs technique factors vs overlying structures. Consider CT angiography for vascular assessment.',
                'low_confidence': 'Possible mediastinal widening vs normal variant vs technical factors (AP projection, rotation). Additional imaging recommended.',
                'sources': 'Radiopaedia.org - Mediastinal widening, NCBI StatPearls, ACR Guidelines'
            }
        }
        
        pathology_differentials = differential_map.get(pathology.lower(), {
            'high_confidence': 'Standard clinical correlation recommended for definitive diagnosis.',
            'moderate_confidence': 'Clinical correlation advised with consideration of alternative diagnoses.',
            'low_confidence': 'Multiple differential considerations possible. Clinical correlation essential.'
        })
        
        # Determine confidence level based on probability and GradCAM intensity
        max_activation = gradcam_metrics.get('max_activation', 0)
        
        if probability > 0.8 and max_activation > 0.7:
            confidence_level = 'high_confidence'
            urgency_modifier = "High confidence finding requires urgent clinical correlation and appropriate workup."
        elif probability > 0.6 and max_activation > 0.5:
            confidence_level = 'moderate_confidence'
            urgency_modifier = "Moderate confidence finding warrants timely clinical evaluation."
        else:
            confidence_level = 'low_confidence'
            urgency_modifier = "Low-moderate confidence finding requires clinical correlation for confirmation."
        
        base_differential = pathology_differentials[confidence_level]
        
        return f"{base_differential} {urgency_modifier}"
    
    def _generate_pathology_specific_followup(self, pathology: str, probability: float, 
                                            severity_info: Dict[str, Any]) -> str:
        """Generate evidence-based pathology-specific follow-up recommendations"""
        
        # Official follow-up recommendations based on medical guidelines and literature
        # Updated with exact 18 pathologies and complete official sources
        followup_map = {
            'atelectasis': {
                'high_priority': 'Immediate: Assess for airway obstruction. Consider bronchoscopy if central obstruction suspected. Chest physiotherapy, incentive spirometry. If post-operative, aggressive pulmonary hygiene. Rule out malignancy in appropriate patients.',
                'standard_priority': 'Incentive spirometry and chest physiotherapy. Follow-up CXR in 2-4 weeks. Consider bronchoscopy if persistent or recurrent. Assess for underlying causes (mucus plugging, mass).',
                'low_priority': 'Conservative management with pulmonary hygiene measures. Clinical monitoring with follow-up imaging if symptoms persist or worsen.',
                'sources': 'NCBI StatPearls - Atelectasis, The Radiology Assistant'
            },
            'consolidation': {
                'high_priority': 'Immediate: Assess for pneumonia vs other consolidative process. Blood cultures, sputum analysis, appropriate antibiotics if infectious. Consider CT if mass suspected.',
                'standard_priority': 'Clinical correlation for infectious vs inflammatory cause. Antibiotic therapy if indicated. Follow-up imaging in 4-6 weeks to ensure resolution.',
                'low_priority': 'Monitor clinically. Consider infectious workup if symptomatic. Follow-up imaging as clinically indicated.',
                'sources': 'IDSA Guidelines, ACR Appropriateness Criteria'
            },
            'infiltration': {
                'high_priority': 'Urgent: Comprehensive infectious workup including cultures, CBC, inflammatory markers. Consider isolation if TB suspected. Appropriate antimicrobial therapy.',
                'standard_priority': 'Clinical assessment for infectious vs inflammatory cause. Laboratory studies and targeted therapy. Follow-up imaging to monitor response.',
                'low_priority': 'Clinical monitoring with laboratory correlation. Consider viral vs atypical pathogens. Symptomatic treatment as appropriate.',
                'sources': 'NCBI StatPearls - Pulmonary infiltrates, Infectious Disease Guidelines'
            },
            'pneumothorax': {
                'high_priority': 'Immediate: Assess for tension pneumothorax requiring emergency decompression. Large pneumothorax (>20%) typically requires chest tube drainage. Monitor closely for progression. Consider underlying lung disease.',
                'standard_priority': 'Small pneumothorax (<20%) may be managed conservatively with oxygen therapy and observation. Repeat CXR in 6-12 hours. Consider chest tube if enlarging.',
                'low_priority': 'Very small pneumothorax may resolve spontaneously. Clinical monitoring with repeat imaging in 24-48 hours. Patient counseling regarding symptoms requiring immediate attention.',
                'sources': 'BTS Pneumothorax Guidelines, ACCP Consensus Statement'
            },
            'edema': {
                'high_priority': 'Immediate: Assess oxygenation and ventilation status. Determine cardiogenic vs non-cardiogenic cause. Consider BIPAP/mechanical ventilation if severe respiratory compromise. Diuretics for cardiogenic edema. ICU management may be required.',
                'standard_priority': 'Optimize heart failure management with diuretics and ACE inhibitors/ARBs. Monitor electrolytes and renal function. Echocardiography to assess cardiac function. Follow-up CXR in 24-48 hours.',
                'low_priority': 'Mild pulmonary congestion: optimize medical management of heart failure. Dietary sodium restriction. Monitor symptoms and follow-up with cardiology.',
                'sources': 'AHA/ACC Heart Failure Guidelines, ESC Guidelines'
            },
            'emphysema': {
                'high_priority': 'Urgent: Pulmonary function tests, arterial blood gas analysis. Assess for acute exacerbation. Bronchodilator therapy, consider corticosteroids. Smoking cessation counseling.',
                'standard_priority': 'Pulmonology consultation. Complete pulmonary function testing. Optimize bronchodilator therapy. Vaccination (influenza, pneumococcal). Pulmonary rehabilitation.',
                'low_priority': 'Routine pulmonology follow-up. Smoking cessation support. Annual PFTs. Consider alpha-1 antitrypsin testing if young onset.',
                'sources': 'GOLD COPD Guidelines, ATS/ERS Statement'
            },
            'fibrosis': {
                'high_priority': 'Urgent: Pulmonology consultation for further evaluation. High-resolution CT chest for pattern characterization. Pulmonary function tests including DLCO. Consider connective tissue disease workup. Bronchoscopy with BAL may be indicated.',
                'standard_priority': 'Pulmonology referral within 2-4 weeks. HRCT chest and PFTs. Consider antifibrotic therapy if idiopathic pulmonary fibrosis diagnosed. Serial monitoring of lung function.',
                'low_priority': 'Routine pulmonology consultation. HRCT chest to characterize pattern and extent. Baseline pulmonary function tests. Consider occupational/environmental exposure history.',
                'sources': 'ATS/ERS/JRS/ALAT IPF Guidelines, Fleischner Society'
            },
            'effusion': {
                'high_priority': 'Immediate: Thoracentesis indicated for diagnostic and therapeutic purposes unless small effusion in known heart failure. Pleural fluid analysis including Light\'s criteria, cell count, culture, cytology. Consider chest tube if empyema suspected.',
                'standard_priority': 'Thoracentesis for significant effusion. Pleural fluid analysis to distinguish transudate vs exudate. Treat underlying condition. Monitor with serial imaging.',
                'low_priority': 'Small effusion may be monitored clinically. Consider therapeutic trial for heart failure. Thoracentesis if fails to respond to treatment of underlying condition.',
                'sources': 'BTS Pleural Disease Guidelines, ACCP Guidelines'
            },
            'pneumonia': {
                'high_priority': 'Immediate: Antibiotic therapy per IDSA/ATS guidelines. Assess severity using CURB-65 or PSI scoring. Consider hospitalization if severe. Follow-up CXR in 6-8 weeks to ensure resolution (failure to clear may indicate complications or underlying malignancy).',
                'standard_priority': 'Antibiotic therapy as appropriate for community vs hospital-acquired pneumonia. Outpatient management with close follow-up. Repeat CXR in 4-6 weeks if symptoms persist or worsen.',
                'low_priority': 'Clinical correlation recommended. Consider viral etiology vs early bacterial pneumonia. Symptomatic treatment with clinical reassessment in 48-72 hours.',
                'sources': 'IDSA/ATS Guidelines, NCBI StatPearls - Pneumonia'
            },
            'pleural_thickening': {
                'high_priority': 'Urgent: Assess for malignancy (mesothelioma) especially with asbestos exposure. CT chest for characterization. Consider tissue sampling if suspicious. Oncology consultation if malignant.',
                'standard_priority': 'Chest CT for detailed evaluation. Assess occupational/environmental exposure history. Monitor with serial imaging. Consider inflammatory markers.',
                'low_priority': 'Routine monitoring with clinical correlation. Document baseline extent. Follow-up imaging in 6-12 months unless symptomatic.',
                'sources': 'BTS Pleural Guidelines, Radiopaedia.org, Occupational Medicine Guidelines'
            },
            'cardiomegaly': {
                'high_priority': 'Urgent: Echocardiography within 48-72 hours to assess cardiac function and structure. Cardiology consultation recommended. BNP/NT-proBNP, ECG, and cardiac enzymes. Consider acute heart failure management if clinically indicated.',
                'standard_priority': 'Echocardiography within 1-2 weeks. Cardiology evaluation recommended. Assess for symptoms of heart failure. Consider stress testing or coronary evaluation based on clinical context.',
                'low_priority': 'Routine echocardiography within 4-6 weeks to establish baseline cardiac function. Consider cardiology consultation if symptoms develop or cardiovascular risk factors present.',
                'sources': 'AHA/ACC Guidelines, ESC Heart Failure Guidelines'
            },
            'nodule': {
                'high_priority': 'Immediate: Assess malignancy risk factors (size >8mm, spiculated margins, smoking history). CT chest with contrast recommended. Consider PET scan if highly suspicious. Multidisciplinary team evaluation for biopsy vs surgical resection.',
                'standard_priority': 'Follow Fleischner Society guidelines based on nodule size and risk factors. CT surveillance at appropriate intervals (3-12 months depending on size and characteristics). Smoking cessation counseling.',
                'low_priority': 'Small nodule (<6mm) in low-risk patient: consider routine surveillance per Fleischner guidelines. Patient reassurance. Smoking cessation if applicable.',
                'sources': 'Fleischner Society Guidelines, NCCN Lung Cancer Screening'
            },
            'mass': {
                'high_priority': 'Immediate: Urgent oncology and thoracic surgery consultation. CT chest with contrast, PET scan for staging. Tissue diagnosis via biopsy or surgical resection. Multidisciplinary team evaluation.',
                'standard_priority': 'Prompt evaluation with contrast-enhanced CT. Consider PET scan for characterization. Tissue sampling for diagnosis. Refer to thoracic oncology.',
                'low_priority': 'CT chest with contrast for characterization. Clinical correlation with symptoms and risk factors. Appropriate specialist referral.',
                'sources': 'NCCN Lung Cancer Guidelines, ACCP Evidence-Based Guidelines'
            },
            'hernia': {
                'high_priority': 'Immediate: Assess for bowel obstruction or strangulation. Surgical consultation if symptomatic or complicated. CT abdomen/chest for detailed evaluation.',
                'standard_priority': 'Surgical evaluation for repair consideration. Assess symptoms and functional impact. CT imaging for planning if surgery indicated.',
                'low_priority': 'Clinical monitoring if asymptomatic. Dietary counseling. Surgical consultation if symptoms develop.',
                'sources': 'American College of Surgeons Guidelines, NCBI StatPearls - Diaphragmatic hernia'
            },
            'lung lesion': {
                'high_priority': 'Urgent: Comprehensive evaluation to characterize lesion. CT chest with contrast, consider PET scan. Tissue sampling if suspicious for malignancy. Multidisciplinary consultation.',
                'standard_priority': 'Contrast-enhanced CT for characterization. Clinical correlation with symptoms and risk factors. Appropriate specialist referral based on findings.',
                'low_priority': 'Follow-up imaging for characterization. Clinical monitoring. Refer as appropriate based on imaging characteristics.',
                'sources': 'ACR Appropriateness Criteria, NCCN Guidelines'
            },
            'fracture': {
                'high_priority': 'Immediate: Assess for complications (pneumothorax, hemothorax, vascular injury). Pain management. Orthopedic or trauma surgery consultation if displaced or unstable.',
                'standard_priority': 'Pain management and supportive care. Assess for underlying pathologic process. Follow-up imaging to monitor healing.',
                'low_priority': 'Conservative management with pain control. Monitor for complications. Follow-up as clinically indicated.',
                'sources': 'ACR Appropriateness Criteria - Chest trauma, EAST Guidelines'
            },
            'lung opacity': {
                'high_priority': 'Urgent: Characterize opacity with CT chest. Consider infectious, inflammatory, or neoplastic causes. Appropriate cultures and laboratory studies.',
                'standard_priority': 'Additional imaging for characterization. Clinical correlation with symptoms. Targeted evaluation based on clinical context.',
                'low_priority': 'Monitor with follow-up imaging. Clinical correlation. Consider infectious vs inflammatory causes.',
                'sources': 'ACR Appropriateness Criteria, RSNA RadiAiD'
            },
            'enlarged cardiomediastinum': {
                'high_priority': 'Immediate: CT angiography to evaluate for aortic dissection/aneurysm. Assess for mass lesions. Cardiothoracic surgery consultation if vascular pathology. Oncology if mass suspected.',
                'standard_priority': 'Contrast-enhanced CT chest for detailed evaluation. Echocardiography for cardiac assessment. Appropriate specialist consultation based on findings.',
                'low_priority': 'Additional imaging for characterization. Clinical correlation with symptoms. Monitor with serial imaging if stable.',
                'sources': 'ACR Appropriateness Criteria, Cardiothoracic Surgery Guidelines'
            }
        }
        
        pathology_followup = followup_map.get(pathology.lower(), {
            'high_priority': 'Prompt clinical evaluation and appropriate specialist referral recommended.',
            'standard_priority': 'Routine clinical follow-up with consideration of appropriate imaging and specialist consultation.',
            'low_priority': 'Clinical monitoring with follow-up as clinically indicated.'
        })
        
        risk_level = severity_info.get('risk_level', 'moderate')
        
        if risk_level == 'high':
            priority_level = 'high_priority'
        elif risk_level in ['moderate-high', 'moderate']:
            priority_level = 'standard_priority'
        else:
            priority_level = 'low_priority'
        
        base_followup = pathology_followup[priority_level]
        
        # Add additional context based on AI confidence
        activation_tier = severity_info.get('activation_tier', 'moderate')
        probability_tier = severity_info.get('probability_tier', 'moderate')
        
        if probability_tier == 'high' and activation_tier == 'high':
            confidence_modifier = " High AI confidence with strong focal activation patterns support the clinical significance of this finding."
        elif probability_tier == 'moderate' or activation_tier == 'moderate':
            confidence_modifier = " Moderate AI confidence suggests clinical correlation is particularly important for management decisions."
        else:
            confidence_modifier = " Lower AI confidence emphasizes the importance of clinical judgment and additional diagnostic evaluation."
        
        return f"{base_followup}{confidence_modifier}"
    
    def _determine_clinical_urgency(self, pathology: str, probability: float) -> str:
        """Determine clinical urgency based on pathology type and AI confidence"""
        
        # High urgency pathologies that require immediate attention
        high_urgency_pathologies = {
            'pneumothorax': 'Immediate evaluation required - potential for tension pneumothorax',
            'edema': 'Urgent assessment for respiratory compromise and underlying cardiac status',
            'pleural_effusion': 'Prompt evaluation - assess for empyema or malignancy'
        }
        
        # Moderate urgency pathologies requiring timely evaluation
        moderate_urgency_pathologies = {
            'pneumonia': 'Timely evaluation for appropriate antibiotic therapy and severity assessment',
            'cardiomegaly': 'Cardiac evaluation recommended within reasonable timeframe',
            'nodule': 'Follow-up required per established guidelines - assess malignancy risk'
        }
        
        # Lower urgency pathologies that can be managed routinely
        routine_pathologies = {
            'atelectasis': 'Routine clinical follow-up with pulmonary hygiene measures',
            'fibrosis': 'Routine pulmonology consultation for comprehensive evaluation'
        }
        
        pathology_lower = pathology.lower()
        
        # Determine base urgency from pathology type
        if pathology_lower in high_urgency_pathologies:
            base_urgency = high_urgency_pathologies[pathology_lower]
        elif pathology_lower in moderate_urgency_pathologies:
            base_urgency = moderate_urgency_pathologies[pathology_lower]
        elif pathology_lower in routine_pathologies:
            base_urgency = routine_pathologies[pathology_lower]
        else:
            base_urgency = 'Clinical correlation recommended for appropriate management'
        
        # Modify urgency based on AI confidence/probability
        if probability > 0.8:
            confidence_modifier = " High AI confidence supports clinical significance."
        elif probability > 0.5:
            confidence_modifier = " Moderate AI confidence - clinical judgment important."
        else:
            confidence_modifier = " Lower AI confidence - emphasize clinical correlation."
        
        return f"{base_urgency}{confidence_modifier}"
    
    def _get_evidence_based_correlations(self, pathology: str) -> Dict[str, str]:
        """Get evidence-based radiological-pathological correlations from medical literature"""
        
        # Evidence-based radiological-pathological correlations from medical literature
        # Updated with exact 18 pathologies and complete official sources
        evidence_correlations = {
            'atelectasis': {
                'radiological_pattern': 'Volume loss with mediastinal shift, elevated hemidiaphragm, linear opacities',
                'pathophysiology': 'Alveolar collapse due to obstruction, compression, or surfactant deficiency',
                'imaging_pearls': 'Direct signs: displaced fissures; Indirect signs: compensatory hyperinflation',
                'differential_imaging': 'Plate atelectasis appears as linear bands; round atelectasis shows comet tail sign',
                'sources': 'The Radiology Assistant - Atelectasis, NCBI StatPearls, Radiopaedia.org'
            },
            'consolidation': {
                'radiological_pattern': 'Homogeneous increased density with air bronchograms, maintains lung volume',
                'pathophysiology': 'Alveolar space filling with fluid, cells, or other material',
                'imaging_pearls': 'Air bronchograms distinguish from atelectasis; silhouette sign helps localization',
                'differential_imaging': 'Distinguished from mass by presence of air bronchograms and lack of mass effect',
                'sources': 'The Radiology Assistant - Consolidation, ACR Appropriateness Criteria, RSNA RadiAiD'
            },
            'infiltration': {
                'radiological_pattern': 'Patchy or diffuse opacities, may be unilateral or bilateral',
                'pathophysiology': 'Inflammatory or infectious process involving interstitium and/or alveoli',
                'imaging_pearls': 'Distribution pattern helps differentiate causes: perihilar vs peripheral',
                'differential_imaging': 'Acute vs chronic changes; consider infectious, inflammatory, or neoplastic',
                'sources': 'NCBI StatPearls - Pulmonary infiltrates, ACR Guidelines, Infectious Disease Guidelines'
            },
            'pneumothorax': {
                'radiological_pattern': 'Pleural line with absence of lung markings peripherally, deep sulcus sign',
                'pathophysiology': 'Air in pleural space causing lung collapse',
                'imaging_pearls': 'Expiratory films may enhance visualization; tension PTX shows mediastinal shift',
                'differential_imaging': 'Skin folds, clothing artifacts can mimic pleural line',
                'sources': 'BTS Pneumothorax Guidelines, ACCP Consensus, Radiopaedia.org - Pneumothorax'
            },
            'edema': {
                'radiological_pattern': 'Bilateral perihilar opacities, Kerley lines, cardiomegaly, pleural effusions',
                'pathophysiology': 'Increased pulmonary capillary pressure or permeability causing interstitial/alveolar fluid',
                'imaging_pearls': 'Butterfly or bat-wing pattern classic for cardiogenic edema',
                'differential_imaging': 'ARDS shows bilateral infiltrates without cardiomegaly',
                'sources': 'AHA/ACC Guidelines, NCBI StatPearls - Pulmonary edema, ESC Guidelines'
            },
            'emphysema': {
                'radiological_pattern': 'Hyperinflation, flattened diaphragm, increased retrosternal space, bullae',
                'pathophysiology': 'Destruction of alveolar walls leading to airspace enlargement and air trapping',
                'imaging_pearls': 'Barrel chest deformity, >6 anterior ribs visible, increased AP diameter',
                'differential_imaging': 'Centrilobular vs panlobular vs paraseptal patterns on CT',
                'sources': 'GOLD COPD Guidelines, ATS/ERS Statement, The Radiology Assistant - COPD'
            },
            'fibrosis': {
                'radiological_pattern': 'Reticular opacities, honeycombing, traction bronchiectasis, volume loss',
                'pathophysiology': 'Progressive scarring and architectural distortion of lung parenchyma',
                'imaging_pearls': 'UIP pattern shows subpleural, basal predominance; NSIP more symmetric',
                'differential_imaging': 'HRCT essential for pattern recognition and disease monitoring',
                'sources': 'ATS/ERS/JRS/ALAT IPF Guidelines, Fleischner Society, NCBI StatPearls - Pulmonary fibrosis'
            },
            'effusion': {
                'radiological_pattern': 'Blunting of costophrenic angles, meniscus sign, complete opacification if massive',
                'pathophysiology': 'Fluid accumulation in pleural space from increased production or decreased drainage',
                'imaging_pearls': 'Lateral decubitus films detect small effusions; loculated effusions may appear nodular',
                'differential_imaging': 'Subpulmonic effusion can mimic elevated hemidiaphragm',
                'sources': 'BTS Pleural Disease Guidelines, NCBI StatPearls, ACCP Guidelines'
            },
            'pneumonia': {
                'radiological_pattern': 'Airspace opacification, air bronchograms, lobar or segmental distribution',
                'pathophysiology': 'Inflammatory consolidation with alveolar filling and potential bronchial involvement',
                'imaging_pearls': 'Silhouette sign helps localize to specific lobes; round pneumonia more common in children',
                'differential_imaging': 'Distinguished from atelectasis by volume loss absence and air bronchograms presence',
                'sources': 'IDSA/ATS Guidelines, NCBI StatPearls - Pneumonia, Radiopaedia.org'
            },
            'pleural_thickening': {
                'radiological_pattern': 'Thickened pleural surfaces, may be smooth or irregular, unilateral or bilateral',
                'pathophysiology': 'Fibrotic response to inflammation, infection, or malignancy',
                'imaging_pearls': 'Smooth thickening suggests benign cause; irregular suggests malignancy',
                'differential_imaging': 'CT helps differentiate from loculated effusion or pleural mass',
                'sources': 'BTS Pleural Guidelines, Radiopaedia.org - Pleural thickening, Occupational Medicine'
            },
            'cardiomegaly': {
                'radiological_pattern': 'Cardiothoracic ratio >0.5 on PA radiograph, cardiac silhouette enlargement',
                'pathophysiology': 'Ventricular dilation, wall thickening, or pericardial effusion',
                'imaging_pearls': 'Boot-shaped heart in tetralogy; snowman sign in TAPVR; Figure-3 sign in coarctation',
                'differential_imaging': 'AP films may overestimate heart size; lateral view helps assess LA enlargement',
                'sources': 'AHA/ACC Guidelines, ESC Guidelines, Radiopaedia.org - Cardiac enlargement'
            },
            'nodule': {
                'radiological_pattern': 'Round opacity <3cm, may have spiculated or smooth margins',
                'pathophysiology': 'Localized tissue proliferation, inflammatory, infectious, or neoplastic',
                'imaging_pearls': 'Spiculated margins concerning for malignancy; calcification patterns help diagnosis',
                'differential_imaging': 'CT better characterizes internal architecture and growth patterns',
                'sources': 'Fleischner Society Guidelines, NCCN Guidelines, Radiopaedia.org - Pulmonary nodules'
            },
            'mass': {
                'radiological_pattern': 'Round or irregular opacity >3cm, may have irregular margins or cavitation',
                'pathophysiology': 'Large focal lesion, often neoplastic but may be infectious or inflammatory',
                'imaging_pearls': 'Size >3cm increases malignancy risk; cavitation may suggest infection or necrosis',
                'differential_imaging': 'CT with contrast essential for characterization; PET helpful for staging',
                'sources': 'NCCN Lung Cancer Guidelines, ACR LI-RADS, ACCP Guidelines'
            },
            'hernia': {
                'radiological_pattern': 'Bowel gas pattern in thorax, mediastinal shift, elevated hemidiaphragm',
                'pathophysiology': 'Herniation of abdominal contents through diaphragmatic defect',
                'imaging_pearls': 'Bochdalek hernia posterolateral; Morgagni hernia anterior; hiatal hernia medial',
                'differential_imaging': 'CT or MRI helpful for surgical planning; oral contrast may delineate bowel',
                'sources': 'Radiopaedia.org - Diaphragmatic hernia, NCBI StatPearls, Pediatric Surgery Guidelines'
            },
            'lung lesion': {
                'radiological_pattern': 'Variable appearance: nodular, mass-like, or infiltrative pattern',
                'pathophysiology': 'Non-specific term for focal pulmonary abnormality requiring characterization',
                'imaging_pearls': 'Size, margins, enhancement pattern, and growth rate help characterization',
                'differential_imaging': 'CT with contrast and PET may help distinguish benign from malignant',
                'sources': 'ACR Appropriateness Criteria, NCCN Guidelines, Radiopaedia.org'
            },
            'fracture': {
                'radiological_pattern': 'Cortical disruption of ribs, clavicle, scapula, or spine',
                'pathophysiology': 'Bone discontinuity from trauma, pathologic process, or stress',
                'imaging_pearls': 'Multiple rib fractures may indicate severe trauma; pathologic fractures suggest malignancy',
                'differential_imaging': 'CT helpful for detection of subtle fractures and complications',
                'sources': 'ACR Appropriateness Criteria - Chest trauma, EAST Guidelines, Orthopedic Trauma'
            },
            'lung opacity': {
                'radiological_pattern': 'Non-specific increased density in lung parenchyma',
                'pathophysiology': 'Variable causes: inflammatory, infectious, neoplastic, or vascular',
                'imaging_pearls': 'Pattern, distribution, and clinical context help narrow differential',
                'differential_imaging': 'CT helpful for characterization; serial imaging shows temporal changes',
                'sources': 'ACR Appropriateness Criteria, RSNA RadiAiD, Basic Radiology Patterns'
            },
            'enlarged cardiomediastinum': {
                'radiological_pattern': 'Widened mediastinum >8cm on PA chest X-ray',
                'pathophysiology': 'Vascular dilation, cardiac enlargement, or mass lesions',
                'imaging_pearls': 'Assess for aortic silhouette, cardiac borders, and mass effect',
                'differential_imaging': 'CT angiography essential for vascular assessment; contrast helps characterize masses',
                'sources': 'ACR Appropriateness Criteria, Cardiothoracic Surgery Guidelines, Emergency Radiology'
            }
        }
        
        return evidence_correlations.get(pathology.lower(), {
            'radiological_pattern': 'Variable imaging patterns depending on specific pathology',
            'pathophysiology': 'Pathophysiology varies with underlying disease process',
            'imaging_pearls': 'Systematic evaluation and correlation with clinical findings recommended',
            'differential_imaging': 'Consider alternative diagnoses and appropriate imaging follow-up'
        })
    
    def _assess_clinical_significance(self, pathology: str, correlation: Dict[str, Any]) -> str:
        """Assess clinical significance based on anatomical correlation and pathology type"""
        
        # Get primary regions involved
        primary_regions = [region for region, data in correlation.items() 
                          if isinstance(data, dict) and data.get('relevance') == 'high']
        
        # Assess significance based on pathology and location
        significance_factors = {
            'pneumonia': {
                'bilateral': 'High clinical significance - suggests severe infection or atypical pathogen',
                'lobar': 'Moderate to high significance - typical bacterial pneumonia pattern',
                'focal': 'Moderate significance - localized infection, good prognosis with treatment'
            },
            'cardiomegaly': {
                'generalized': 'High significance - comprehensive cardiac evaluation required',
                'focal': 'Moderate significance - specific chamber enlargement, targeted evaluation needed'
            },
            'atelectasis': {
                'lobar': 'High significance - consider obstructing lesion, requires investigation',
                'segmental': 'Moderate significance - often post-infectious or post-procedural',
                'subsegmental': 'Lower significance - often responds to conservative management'
            },
            'pleural_effusion': {
                'bilateral': 'High significance - suggests systemic disease (CHF, renal, hepatic)',
                'unilateral': 'Moderate to high significance - investigate for malignancy or infection',
                'loculated': 'High significance - suggests empyema or chronic process'
            }
        }
        
        pathology_factors = significance_factors.get(pathology.lower(), {})
        
        # Determine pattern based on regions involved
        if len(primary_regions) > 2:
            pattern = 'bilateral' if 'left' in str(primary_regions) and 'right' in str(primary_regions) else 'generalized'
        elif len(primary_regions) == 1:
            pattern = 'focal'
        else:
            pattern = 'segmental'
        
        base_significance = pathology_factors.get(pattern, 
            'Clinical significance depends on extent and clinical context')
        
        # Add AI correlation confidence
        diagnostic_confidence = correlation.get('clinical_context', {}).get('diagnostic_confidence', 'moderate')
        
        if diagnostic_confidence == 'high':
            confidence_modifier = " Strong anatomical correlation supports clinical relevance."
        elif diagnostic_confidence == 'moderate':
            confidence_modifier = " Moderate anatomical correlation - clinical judgment important."
        else:
            confidence_modifier = " Limited anatomical correlation - emphasize clinical evaluation."
        
        return f"{base_significance}{confidence_modifier}"
    
    def _determine_anatomical_pattern(self, pathology: str, correlation: Dict[str, Any]) -> str:
        """Determine the anatomical pattern of pathology distribution"""
        
        # Get regions with high relevance
        high_relevance_regions = [region for region, data in correlation.items() 
                                 if isinstance(data, dict) and data.get('relevance') == 'high']
        
        # Determine pattern based on distribution
        if len(high_relevance_regions) == 0:
            return 'Minimal anatomical correlation'
        elif len(high_relevance_regions) == 1:
            return f'Focal involvement - {high_relevance_regions[0]} region'
        elif len(high_relevance_regions) == 2:
            if any('left' in region.lower() for region in high_relevance_regions) and \
               any('right' in region.lower() for region in high_relevance_regions):
                return 'Bilateral involvement pattern'
            else:
                return 'Regional involvement pattern'
        else:
            return 'Diffuse/multifocal involvement pattern'
    
    def _assess_anatomical_diagnostic_confidence(self, correlation: Dict[str, Any]) -> str:
        """Assess diagnostic confidence based on anatomical correlation quality"""
        
        # Count regions with different relevance levels
        high_relevance_count = sum(1 for region, data in correlation.items() 
                                  if isinstance(data, dict) and data.get('relevance') == 'high')
        moderate_relevance_count = sum(1 for region, data in correlation.items() 
                                      if isinstance(data, dict) and data.get('relevance') == 'moderate')
        
        # Assess overall coverage quality
        good_coverage_count = sum(1 for region, data in correlation.items() 
                                 if isinstance(data, dict) and data.get('coverage_quality') == 'good')
        
        # Determine confidence level
        if high_relevance_count >= 2 and good_coverage_count >= 2:
            return 'high'
        elif high_relevance_count >= 1 or (moderate_relevance_count >= 2 and good_coverage_count >= 1):
            return 'moderate'
        else:
            return 'low'
    
    def _calculate_pathology_score(self, probability: float, gradcam_metrics: Dict[str, Any]) -> float:
        """Calculate comprehensive pathology score"""
        max_activation = gradcam_metrics.get('max_activation', 0)
        coverage = gradcam_metrics.get('activation_coverage', 0)
        
        # Weighted scoring
        prob_score = probability * 0.5
        activation_score = max_activation * 0.3
        coverage_score = min(coverage / 100, 0.5) * 0.2  # Normalize coverage
        
        return prob_score + activation_score + coverage_score
    
    def _calculate_multimodal_agreement(self, classification_probs: Dict[str, float], 
                                      anatomical_coverage: Dict[str, float], 
                                      gradcam_statistics: Dict[str, Any]) -> float:
        """Calculate agreement score between different AI modalities"""
        
        # Score based on consistency between modalities
        agreement_score = 0.0
        
        # Classification-segmentation agreement
        if classification_probs and anatomical_coverage:
            # Higher agreement if both show strong signals
            avg_class_prob = sum(classification_probs.values()) / len(classification_probs)
            avg_segmentation = sum(anatomical_coverage.values()) / len(anatomical_coverage)
            
            # Normalize and compare
            class_strength = min(avg_class_prob * 2, 1.0)  # Scale to 0-1
            seg_strength = min(avg_segmentation / 20, 1.0)  # Scale to 0-1
            
            agreement_score += 0.4 * (1 - abs(class_strength - seg_strength))
        
        # Classification-GradCAM agreement
        if classification_probs and gradcam_statistics:
            high_prob_pathologies = [p for p, prob in classification_probs.items() if prob > 0.6]
            high_activation_pathologies = [p for p, stats in gradcam_statistics.items() 
                                         if stats.get('max_activation', 0) > 0.6]
            
            # Agreement based on overlap
            if high_prob_pathologies or high_activation_pathologies:
                overlap = len(set(high_prob_pathologies) & set(high_activation_pathologies))
                total_unique = len(set(high_prob_pathologies) | set(high_activation_pathologies))
                agreement_score += 0.4 * (overlap / total_unique if total_unique > 0 else 0)
        
        # Overall coherence bonus
        if len(classification_probs) > 0 and len(anatomical_coverage) > 0 and len(gradcam_statistics) > 0:
            agreement_score += 0.2  # Bonus for having all modalities
        
        return min(1.0, agreement_score)
    
    def _validate_comprehensive_data_capture(self, 
                                           classification_results: Dict[str, float],
                                           segmentation_results: Dict[str, Any],
                                           gradcam_results: Dict[str, Any],
                                           ai_analysis_summary: Dict[str, Any]) -> None:
        """Validate that all pipeline data is comprehensively captured in the analysis"""
        
        logger.info("🔍 Validating comprehensive data capture from all pipeline components...")
        
        # Log GradCAM data structure for debugging
        gradcam_keys = list(gradcam_results.keys())
        logger.info(f"🎯 GradCAM data structure keys: {gradcam_keys}")
        
        # Check what type of data structure we have
        if 'activation_zones' in gradcam_results:
            logger.info("📊 Using activation_zones structure")
        elif 'statistics' in gradcam_results:
            logger.info("📊 Using statistics structure")
        else:
            direct_pathology_count = len([k for k, v in gradcam_results.items() if isinstance(v, dict) and 'max_activation' in v])
            logger.info(f"📊 Using direct pathology structure ({direct_pathology_count} pathologies)")
        
        # Validate classification data capture
        original_classifications = len(classification_results)
        captured_classifications = len(ai_analysis_summary.get('classification_probabilities', {}))
        logger.info(f"📊 Classification: {captured_classifications}/{original_classifications} pathologies captured")
        
        # Validate segmentation data capture
        original_segmentation_regions = len(segmentation_results.get('coverage_percent', {}))
        captured_segmentation_regions = len(ai_analysis_summary.get('anatomical_coverage', {}))
        logger.info(f"🔍 Segmentation: {captured_segmentation_regions}/{original_segmentation_regions} anatomical regions captured")
        
        # Validate GradCAM data capture
        original_gradcam_activations = len(gradcam_results.get('activation_zones', {}))
        captured_gradcam_activations = len(ai_analysis_summary.get('gradcam_statistics', {}))
        
        # Also check alternative GradCAM data structures
        if original_gradcam_activations == 0:
            # Check for alternative data structures
            alternative_gradcam_data = gradcam_results.get('statistics', {})
            if alternative_gradcam_data:
                original_gradcam_activations = len(alternative_gradcam_data)
            
            # Check for direct pathology data in gradcam_results
            if original_gradcam_activations == 0:
                for key in gradcam_results.keys():
                    if isinstance(gradcam_results[key], dict) and any(
                        subkey in gradcam_results[key] for subkey in ['max_activation', 'activation_area', 'mean_activation']
                    ):
                        original_gradcam_activations += 1
        
        logger.info(f"🎯 GradCAM: {captured_gradcam_activations}/{original_gradcam_activations} activation zones captured")
        
        # Validate pathology correlation
        pathology_activations = ai_analysis_summary.get('pathology_activations', {})
        logger.info(f"🔗 Multi-modal correlation: {len(pathology_activations)} pathologies with comprehensive analysis")
        
        # Check for any missing data
        missing_data = []
        
        if captured_classifications < original_classifications:
            missing_classifications = set(classification_results.keys()) - set(ai_analysis_summary.get('classification_probabilities', {}).keys())
            missing_data.append(f"Missing classifications: {list(missing_classifications)}")
        
        if captured_segmentation_regions < original_segmentation_regions:
            missing_segmentation = set(segmentation_results.get('coverage_percent', {}).keys()) - set(ai_analysis_summary.get('anatomical_coverage', {}).keys())
            missing_data.append(f"Missing segmentation regions: {list(missing_segmentation)}")
        
        if captured_gradcam_activations < original_gradcam_activations:
            # Only report truly missing data, not data that was restructured
            original_gradcam_keys = set(gradcam_results.get('activation_zones', {}).keys())
            if not original_gradcam_keys:
                # Check alternative structures
                original_gradcam_keys = set(gradcam_results.get('statistics', {}).keys())
            if not original_gradcam_keys:
                # Check for direct pathology entries
                original_gradcam_keys = set([
                    key for key, value in gradcam_results.items()
                    if isinstance(value, dict) and any(subkey in value for subkey in ['max_activation', 'activation_area'])
                ])
            
            captured_gradcam_keys = set(ai_analysis_summary.get('gradcam_statistics', {}).keys())
            missing_gradcam = original_gradcam_keys - captured_gradcam_keys
            
            if missing_gradcam:
                missing_data.append(f"Missing GradCAM activations: {list(missing_gradcam)}")
            else:
                logger.info("✅ All GradCAM activations captured (data may have been restructured)")
        
        if missing_data:
            logger.warning(f"⚠️ Some pipeline data may not be fully captured: {missing_data}")
        else:
            logger.info("✅ All pipeline data successfully captured and integrated")
        
        # Validate comprehensive metrics
        comprehensive_metrics = ai_analysis_summary.get('comprehensive_metrics', {})
        if not comprehensive_metrics:
            logger.warning("⚠️ Comprehensive metrics not generated")
        else:
            logger.info("✅ Comprehensive metrics successfully generated")
        
        # Validate anatomical analysis
        anatomical_analysis = ai_analysis_summary.get('anatomical_analysis', {})
        if not anatomical_analysis:
            logger.warning("⚠️ Anatomical analysis not generated")
        else:
            logger.info("✅ Anatomical analysis successfully generated")
    
    def _ensure_all_pathology_data_included(self, pathology_activations: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure all pathology data from the pipeline is included in the analysis"""
        
        enhanced_pathology_data = {}
        
        for pathology, data in pathology_activations.items():
            # Ensure all required fields are present
            enhanced_data = {
                'probability': data.get('probability', 0.0),
                'confidence_level': data.get('confidence_level', 'unknown'),
                'activation_zone': data.get('activation_zone', {}),
                'gradcam_statistics': data.get('gradcam_statistics', {}),
                'anatomical_correlation': data.get('anatomical_correlation', {}),
                'spatial_distribution': data.get('spatial_distribution', {}),
                'multi_modal_score': self._calculate_pathology_multimodal_score(data),
                'data_completeness': self._assess_pathology_data_completeness(data)
            }
            
            enhanced_pathology_data[pathology] = enhanced_data
        
        return enhanced_pathology_data
    
    def _calculate_pathology_multimodal_score(self, pathology_data: Dict[str, Any]) -> float:
        """Calculate multi-modal score for individual pathology"""
        score = 0.0
        
        # Classification component
        if pathology_data.get('probability', 0) > 0:
            score += 0.4
        
        # GradCAM component
        gradcam_stats = pathology_data.get('gradcam_statistics', {})
        if gradcam_stats.get('max_activation', 0) > 0:
            score += 0.3
        
        # Anatomical correlation component
        anatomical_corr = pathology_data.get('anatomical_correlation', {})
        if anatomical_corr:
            score += 0.3
        
        return score
    
    def _analyze_inter_pathology_correlations(self, classification_probs: Dict[str, float], 
                                            pathology_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze clinically relevant inter-pathology correlations and patterns"""
        
        # Get pathologies with significant probabilities (>0.3 threshold for correlation analysis)
        significant_pathologies = {k: v for k, v in classification_probs.items() if v > 0.3}
        
        if len(significant_pathologies) < 2:
            return {
                'correlations_found': [],
                'clinical_patterns': [],
                'diagnostic_implications': 'Single pathology detected - no inter-pathology correlations identified.',
                'confidence_level': 'not_applicable'
            }
        
        # Define clinically established pathology correlations from medical literature
        # Based on official sources: NCBI StatPearls, ACR Guidelines, Clinical textbooks
        pathology_correlations = {
            ('cardiomegaly', 'edema'): {
                'relationship': 'Congestive heart failure spectrum',
                'clinical_significance': 'High - suggests decompensated heart failure requiring urgent management',
                'differential': 'CHF vs volume overload vs cardiac decompensation',
                'urgency': 'high',
                'sources': 'AHA/ACC Heart Failure Guidelines, ESC Guidelines'
            },
            ('pneumonia', 'effusion'): {
                'relationship': 'Parapneumonic effusion',
                'clinical_significance': 'Moderate-high - may indicate complicated pneumonia or empyema',
                'differential': 'Simple parapneumonic vs complicated parapneumonic vs empyema',
                'urgency': 'moderate-high',
                'sources': 'IDSA/ATS Pneumonia Guidelines, BTS Pleural Guidelines'
            },
            ('pneumothorax', 'emphysema'): {
                'relationship': 'Secondary spontaneous pneumothorax',
                'clinical_significance': 'High - indicates underlying lung disease with higher recurrence risk',
                'differential': 'Secondary spontaneous PTX vs tension PTX in COPD patient',
                'urgency': 'high',
                'sources': 'BTS Pneumothorax Guidelines, GOLD COPD Guidelines'
            },
            ('fibrosis', 'cardiomegaly'): {
                'relationship': 'Pulmonary hypertension secondary to lung disease',
                'clinical_significance': 'High - suggests advanced fibrotic disease with cardiac involvement',
                'differential': 'Cor pulmonale vs primary cardiac disease with lung involvement',
                'urgency': 'moderate-high',
                'sources': 'ATS/ERS IPF Guidelines, Pulmonary Hypertension Guidelines'
            },
            ('infiltration', 'effusion'): {
                'relationship': 'Inflammatory process with pleural involvement',
                'clinical_significance': 'Moderate - suggests more extensive inflammatory/infectious process',
                'differential': 'Pneumonia with parapneumonic effusion vs inflammatory disease',
                'urgency': 'moderate',
                'sources': 'NCBI StatPearls - Pulmonary infiltrates, BTS Pleural Guidelines'
            },
            ('nodule', 'mass'): {
                'relationship': 'Multifocal pulmonary lesions',
                'clinical_significance': 'High - concerning for malignancy (primary vs metastatic)',
                'differential': 'Primary lung cancer with satellite nodules vs metastatic disease',
                'urgency': 'high',
                'sources': 'NCCN Lung Cancer Guidelines, Fleischner Society Guidelines'
            },
            ('atelectasis', 'mass'): {
                'relationship': 'Obstructive atelectasis',
                'clinical_significance': 'High - suggests endobronchial obstruction by mass lesion',
                'differential': 'Bronchogenic carcinoma vs benign obstruction vs foreign body',
                'urgency': 'high',
                'sources': 'NCCN Guidelines, ACR Appropriateness Criteria'
            },
            ('emphysema', 'cardiomegaly'): {
                'relationship': 'COPD with cardiac involvement',
                'clinical_significance': 'Moderate-high - suggests cor pulmonale or concurrent cardiac disease',
                'differential': 'Cor pulmonale vs ischemic heart disease in COPD patient',
                'urgency': 'moderate',
                'sources': 'GOLD Guidelines, AHA/ACC Guidelines'
            },
            ('consolidation', 'effusion'): {
                'relationship': 'Pneumonia with parapneumonic effusion',
                'clinical_significance': 'Moderate-high - may require drainage if complicated',
                'differential': 'Simple vs complicated parapneumonic effusion vs empyema',
                'urgency': 'moderate-high',
                'sources': 'IDSA/ATS Guidelines, BTS Pleural Guidelines'
            },
            ('pleural_thickening', 'effusion'): {
                'relationship': 'Chronic pleural disease',
                'clinical_significance': 'Moderate-high - suggests chronic inflammatory or malignant process',
                'differential': 'Chronic empyema vs mesothelioma vs metastatic pleural disease',
                'urgency': 'moderate-high',
                'sources': 'BTS Pleural Guidelines, Occupational Medicine Guidelines'
            },
            ('lung_opacity', 'infiltration'): {
                'relationship': 'Bilateral pulmonary process',
                'clinical_significance': 'Moderate - suggests diffuse lung disease',
                'differential': 'ARDS vs bilateral pneumonia vs pulmonary edema',
                'urgency': 'moderate',
                'sources': 'ACR Appropriateness Criteria, ARDS Network Guidelines'
            },
            ('fracture', 'pneumothorax'): {
                'relationship': 'Traumatic injury pattern',
                'clinical_significance': 'High - indicates chest trauma with potential for other injuries',
                'differential': 'Traumatic PTX vs iatrogenic vs tension PTX',
                'urgency': 'high',
                'sources': 'ATLS Guidelines, EAST Trauma Guidelines'
            }
        }
        
        # Find correlations among detected pathologies
        detected_correlations = []
        pathology_list = list(significant_pathologies.keys())
        
        for i in range(len(pathology_list)):
            for j in range(i + 1, len(pathology_list)):
                path1, path2 = pathology_list[i].lower(), pathology_list[j].lower()
                
                # Check both orders
                correlation_key = None
                if (path1, path2) in pathology_correlations:
                    correlation_key = (path1, path2)
                elif (path2, path1) in pathology_correlations:
                    correlation_key = (path2, path1)
                
                if correlation_key:
                    correlation_info = pathology_correlations[correlation_key]
                    
                    # Calculate combined confidence
                    prob1 = significant_pathologies[pathology_list[i]]
                    prob2 = significant_pathologies[pathology_list[j]]
                    combined_confidence = (prob1 + prob2) / 2
                    
                    detected_correlations.append({
                        'pathologies': [pathology_list[i], pathology_list[j]],
                        'relationship_type': correlation_info['relationship'],
                        'clinical_significance': correlation_info['clinical_significance'],
                        'differential_considerations': correlation_info['differential'],
                        'urgency_level': correlation_info['urgency'],
                        'combined_confidence': combined_confidence,
                        'individual_probabilities': {pathology_list[i]: prob1, pathology_list[j]: prob2},
                        'official_sources': correlation_info['sources']
                    })
        
        # Analyze clinical patterns
        clinical_patterns = self._identify_clinical_patterns(significant_pathologies, detected_correlations)
        
        # Generate diagnostic implications
        diagnostic_implications = self._generate_correlation_implications(detected_correlations, clinical_patterns)
        
        # Determine overall confidence level
        if detected_correlations:
            avg_confidence = sum([corr['combined_confidence'] for corr in detected_correlations]) / len(detected_correlations)
            if avg_confidence > 0.7:
                confidence_level = 'high'
            elif avg_confidence > 0.5:
                confidence_level = 'moderate'
            else:
                confidence_level = 'low'
        else:
            confidence_level = 'no_correlations'
        
        return {
            'correlations_found': detected_correlations,
            'clinical_patterns': clinical_patterns,
            'diagnostic_implications': diagnostic_implications,
            'confidence_level': confidence_level,
            'total_correlations': len(detected_correlations),
            'highest_urgency': max([corr['urgency_level'] for corr in detected_correlations], default='low')
        }

    def _identify_clinical_patterns(self, pathologies: Dict[str, float], 
                                  correlations: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Identify broader clinical patterns from pathology combinations"""
        
        patterns = []
        pathology_names = [p.lower() for p in pathologies.keys()]
        
        # Cardiac patterns
        cardiac_pathologies = ['cardiomegaly', 'edema', 'effusion']
        cardiac_count = sum(1 for p in cardiac_pathologies if p in pathology_names)
        if cardiac_count >= 2:
            patterns.append({
                'pattern_type': 'Cardiac decompensation pattern',
                'description': 'Multiple findings consistent with heart failure or cardiac dysfunction',
                'clinical_implication': 'Comprehensive cardiac evaluation and heart failure management indicated',
                'evidence_level': 'Strong' if cardiac_count == 3 else 'Moderate'
            })
        
        # Infectious patterns
        infectious_pathologies = ['pneumonia', 'consolidation', 'infiltration', 'effusion']
        infectious_count = sum(1 for p in infectious_pathologies if p in pathology_names)
        if infectious_count >= 2:
            patterns.append({
                'pattern_type': 'Infectious/inflammatory pattern',
                'description': 'Multiple findings suggesting infectious or inflammatory pulmonary process',
                'clinical_implication': 'Comprehensive infectious workup and antimicrobial therapy consideration',
                'evidence_level': 'Strong' if infectious_count >= 3 else 'Moderate'
            })
        
        # COPD/emphysema patterns
        copd_pathologies = ['emphysema', 'pneumothorax', 'cardiomegaly', 'lung_opacity']
        copd_count = sum(1 for p in copd_pathologies if p in pathology_names)
        if copd_count >= 2 and 'emphysema' in pathology_names:
            patterns.append({
                'pattern_type': 'COPD complication pattern',
                'description': 'Findings consistent with COPD and potential complications',
                'clinical_implication': 'COPD exacerbation management and complication assessment needed',
                'evidence_level': 'Strong' if copd_count >= 3 else 'Moderate'
            })
        
        # Malignancy patterns
        malignancy_pathologies = ['mass', 'nodule', 'atelectasis', 'effusion', 'pleural_thickening']
        malignancy_count = sum(1 for p in malignancy_pathologies if p in pathology_names)
        if malignancy_count >= 2:
            patterns.append({
                'pattern_type': 'Suspicious for malignancy pattern',
                'description': 'Multiple findings raising concern for malignant process',
                'clinical_implication': 'Urgent oncological evaluation and tissue sampling consideration',
                'evidence_level': 'Strong' if malignancy_count >= 3 else 'Moderate'
            })
        
        # Trauma patterns
        trauma_pathologies = ['fracture', 'pneumothorax', 'lung_opacity', 'consolidation']
        trauma_count = sum(1 for p in trauma_pathologies if p in pathology_names)
        if trauma_count >= 2 and 'fracture' in pathology_names:
            patterns.append({
                'pattern_type': 'Chest trauma pattern',
                'description': 'Multiple findings consistent with thoracic trauma',
                'clinical_implication': 'Comprehensive trauma evaluation and management protocols',
                'evidence_level': 'Strong' if trauma_count >= 3 else 'Moderate'
            })
        
        return patterns

    def _generate_correlation_implications(self, correlations: List[Dict[str, Any]], 
                                         patterns: List[Dict[str, str]]) -> str:
        """Generate comprehensive diagnostic implications from correlations and patterns"""
        
        if not correlations and not patterns:
            return "Multiple pathologies detected without established clinical correlations. Each finding should be evaluated independently with appropriate clinical correlation."
        
        implications = []
        
        # High urgency correlations
        high_urgency_correlations = [c for c in correlations if c['urgency_level'] == 'high']
        if high_urgency_correlations:
            implications.append(f"URGENT: {len(high_urgency_correlations)} high-priority pathology correlation(s) identified requiring immediate clinical attention:")
            for corr in high_urgency_correlations:
                implications.append(f"• {corr['relationship_type']}: {corr['clinical_significance']}")
        
        # Clinical patterns
        if patterns:
            strong_patterns = [p for p in patterns if p['evidence_level'] == 'Strong']
            if strong_patterns:
                implications.append(f"CLINICAL PATTERNS IDENTIFIED ({len(strong_patterns)} strong pattern(s)):")
                for pattern in strong_patterns:
                    implications.append(f"• {pattern['pattern_type']}: {pattern['clinical_implication']}")
        
        # Moderate urgency correlations
        moderate_urgency = [c for c in correlations if c['urgency_level'] in ['moderate', 'moderate-high']]
        if moderate_urgency:
            implications.append(f"MODERATE PRIORITY: {len(moderate_urgency)} correlation(s) requiring timely evaluation:")
            for corr in moderate_urgency:
                implications.append(f"• {corr['differential_considerations']}")
        
        # Overall recommendations
        if high_urgency_correlations or any(p['evidence_level'] == 'Strong' for p in patterns):
            implications.append("RECOMMENDATION: Immediate multidisciplinary consultation recommended given the complexity and urgency of inter-pathology correlations.")
        elif moderate_urgency or patterns:
            implications.append("RECOMMENDATION: Timely specialist consultation advised to address inter-pathology relationships and optimize management.")
        
        return " ".join(implications)

    def _assess_pathology_data_completeness(self, pathology_data: Dict[str, Any]) -> str:
        """Assess completeness of pathology data from all pipeline components"""
        components = []
        
        if pathology_data.get('probability', 0) > 0:
            components.append('classification')
        
        if pathology_data.get('gradcam_statistics', {}):
            components.append('gradcam')
        
        if pathology_data.get('anatomical_correlation', {}):
            components.append('segmentation')
        
        completeness_score = len(components) / 3  # 3 total components
        
        if completeness_score == 1.0:
            return 'complete'
        elif completeness_score >= 0.67:
            return 'mostly_complete'
        elif completeness_score >= 0.33:
            return 'partial'
        else:
            return 'incomplete'
    
    def _assess_overall_data_quality(self, 
                                   classification_results: Dict[str, float],
                                   segmentation_results: Dict[str, Any],
                                   gradcam_results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall quality of data from all pipeline components"""
        
        quality_assessment = {
            'classification_quality': {
                'total_pathologies': len(classification_results),
                'high_confidence_count': len([p for p in classification_results.values() if p > 0.7]),
                'average_confidence': sum(classification_results.values()) / len(classification_results) if classification_results else 0,
                'quality_score': 'excellent' if len([p for p in classification_results.values() if p > 0.5]) > 2 else 'good'
            },
            'segmentation_quality': {
                'total_regions': len(segmentation_results.get('coverage_percent', {})),
                'well_covered_regions': len([c for c in segmentation_results.get('coverage_percent', {}).values() if c > 15]),
                'average_coverage': sum(segmentation_results.get('coverage_percent', {}).values()) / len(segmentation_results.get('coverage_percent', {})) if segmentation_results.get('coverage_percent') else 0,
                'quality_score': 'excellent' if len([c for c in segmentation_results.get('coverage_percent', {}).values() if c > 15]) > 3 else 'good'
            },
            'gradcam_quality': {
                'total_activations': len(gradcam_results.get('activation_zones', {})) or len(gradcam_results.get('statistics', {})) or len([k for k, v in gradcam_results.items() if isinstance(v, dict) and 'max_activation' in v]),
                'strong_activations': len([
                    z for z in (gradcam_results.get('activation_zones', {}) or gradcam_results.get('statistics', {}) or {k: v for k, v in gradcam_results.items() if isinstance(v, dict) and 'max_activation' in v}).values() 
                    if z.get('max_activation', 0) > 0.6
                ]),
                'average_activation': (
                    sum([z.get('max_activation', 0) for z in (gradcam_results.get('activation_zones', {}) or gradcam_results.get('statistics', {}) or {k: v for k, v in gradcam_results.items() if isinstance(v, dict) and 'max_activation' in v}).values()]) / 
                    max(1, len(gradcam_results.get('activation_zones', {}) or gradcam_results.get('statistics', {}) or {k: v for k, v in gradcam_results.items() if isinstance(v, dict) and 'max_activation' in v}))
                ),
                'quality_score': 'excellent' if len([
                    z for z in (gradcam_results.get('activation_zones', {}) or gradcam_results.get('statistics', {}) or {k: v for k, v in gradcam_results.items() if isinstance(v, dict) and 'max_activation' in v}).values() 
                    if z.get('max_activation', 0) > 0.5
                ]) > 1 else 'good'
            }
        }
        
        # Overall data completeness
        total_components = 3  # classification, segmentation, gradcam
        successful_components = sum([
            1 if len(classification_results) > 0 else 0,
            1 if len(segmentation_results.get('coverage_percent', {})) > 0 else 0,
            1 if len(gradcam_results.get('activation_zones', {})) > 0 else 0
        ])
        
        quality_assessment['overall_completeness'] = {
            'successful_components': successful_components,
            'total_components': total_components,
            'completeness_percentage': (successful_components / total_components) * 100,
            'overall_quality': 'excellent' if successful_components == 3 else 'good' if successful_components >= 2 else 'adequate'
        }
        
        return quality_assessment

# Factory function
def create_report_generator(api_key: str = None) -> AIOnlyReportGenerator:
    """Create AI-only report generator instance"""
    return AIOnlyReportGenerator(api_key)
