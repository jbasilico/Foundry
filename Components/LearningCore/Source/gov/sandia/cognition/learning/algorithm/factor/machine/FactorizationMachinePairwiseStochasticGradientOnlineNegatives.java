/*
 * File:            FactorizationMachinePairwiseStochasticGradient.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.algorithm.MeasurablePerformanceAlgorithm;
import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.collection.CollectionUtil;
import gov.sandia.cognition.collection.MultiCollection;
import static gov.sandia.cognition.learning.algorithm.factor.machine.AbstractFactorizationMachineLearner.DEFAULT_BIAS_REGULARIZATION;
import static gov.sandia.cognition.learning.algorithm.factor.machine.AbstractFactorizationMachineLearner.DEFAULT_FACTOR_COUNT;
import static gov.sandia.cognition.learning.algorithm.factor.machine.AbstractFactorizationMachineLearner.DEFAULT_FACTOR_REGULARIZATION;
import static gov.sandia.cognition.learning.algorithm.factor.machine.AbstractFactorizationMachineLearner.DEFAULT_MAX_ITERATIONS;
import static gov.sandia.cognition.learning.algorithm.factor.machine.AbstractFactorizationMachineLearner.DEFAULT_SEED_SCALE;
import static gov.sandia.cognition.learning.algorithm.factor.machine.AbstractFactorizationMachineLearner.DEFAULT_WEIGHT_REGULARIZATION;
import gov.sandia.cognition.learning.data.DatasetUtil;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.TwoVectorEntry;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorEntry;
import gov.sandia.cognition.math.matrix.VectorUnionIterator;
import gov.sandia.cognition.util.ArgumentChecker;
import gov.sandia.cognition.util.DefaultNamedValue;
import gov.sandia.cognition.util.NamedValue;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Random;

/**
 * Implements a pairwise stochastic gradient descent (SGD) for learning a
 * Factorization Machine. The pairwise objective is based on the Bayesian
 * Personalized Ranking (BPR) algorithm.
 * 
 * @author  Justin Basilico
 * @since   3.4.1
 * @see     FactorizationMachine
 */
@PublicationReference(
  title="BPR: Bayesian personalized ranking from implicit feedback",
  author={"Steffen Rendle", "Christoph Freudenthaler", "Zeno Gantner", "Lars Schmidt-Thieme"},
  year=2009,
  type=PublicationType.Conference,
  publication="Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence (UAI)",
  pages={452, 461},
  url="http://www.ismll.uni-hildesheim.de/pub/pdfs/Rendle_et_al2009-Bayesian_Personalized_Ranking.pdf"
)
public class FactorizationMachinePairwiseStochasticGradientOnlineNegatives
    extends FactorizationMachinePairwiseStochasticGradient
    implements MeasurablePerformanceAlgorithm
{
	/** The input data represented as a list for fast access. */
    protected transient ArrayList<? extends InputOutputPair<? extends Vector, Double>> dataList;
    
	private CatalogSensitiveMissingSampleGenerator catalogSensitiveMissingSampleGenerator;
	private int count = 0;
	private int missingCount = 0;
	private int stepCount = 1000000;
    private boolean debugFlag = true;
    
    public CatalogSensitiveMissingSampleGenerator getCatalogSensitiveMissingSampleGenerator() {
		return catalogSensitiveMissingSampleGenerator;
	}

	public void setCatalogSensitiveMissingSampleGenerator(
			CatalogSensitiveMissingSampleGenerator catalogSensitiveMissingSampleGenerator) {
		this.catalogSensitiveMissingSampleGenerator = catalogSensitiveMissingSampleGenerator;
	}

	
    /**
     * Creates a new {@link FactorizationMachinePairwiseStochasticGradientOnlineNegatives}.
     * 
     * @param   factorCount
     *      The number of factors to use. Zero means no factors. Cannot be
     *      negative.
     * @param   learningRate
     *      The learning rate. Must be positive.
     * @param   biasRegularization
     *      The regularization term for the bias. Cannot be negative.
     * @param   weightRegularization
     *      The regularization term for the linear weights. Cannot be negative.
     * @param   factorRegularization
     *      The regularization term for the factor matrix. Cannot be negative.
     * @param   seedScale
     *      The random initialization scale for the factors.
     *      Multiplied by a random Gaussian to initialize each factor value.
     *      Cannot be negative.
     * @param   maxIterations
     *      The maximum number of iterations for the algorithm to run. Cannot
     *      be negative.
     * @param   random 
     *      The random number generator.
     */
    public FactorizationMachinePairwiseStochasticGradientOnlineNegatives(
        final int factorCount,
        final double learningRate,
        final double biasRegularization,
        final double weightRegularization,
        final double factorRegularization,
        final double seedScale,
        final int maxIterations,
        final Random random,
        final CatalogSensitiveMissingSampleGenerator catalogSensitiveMissingSampleGenerator)
    {
        super(factorCount, learningRate, biasRegularization, weightRegularization,
            factorRegularization, seedScale, maxIterations, random);
        
        this.setCatalogSensitiveMissingSampleGenerator(catalogSensitiveMissingSampleGenerator);
    }
    
    @Override
    protected boolean initializeAlgorithm()
    {
        if (!super.initializeAlgorithm())
        {
            return false;
        }

        this.dataList = CollectionUtil.asArrayList(this.data);
        
        // Create all the sub-lists to perform pairwise updates using.
        final MultiCollection<? extends InputOutputPair<? extends Vector, Double>> multi =
            DatasetUtil.asMultiCollection(this.data);
        this.dataPerList = new ArrayList<>(multi.getSubCollectionsCount());
        for (Collection<? extends InputOutputPair<? extends Vector, Double>> entry
            : multi.subCollections())
        {
            this.dataPerList.add(CollectionUtil.asArrayList(entry));
        }
        
        this.totalError = 0.0;
        this.totalChange = 0.0;
        return true;
    }

    /**
     * Performs a single update of step of the stochastic gradient descent
     * by updating according to the given positive example.
     * 
     * @param   example 
     *      The example to do a stochastic gradient step for.
     */
    protected void update(
        final InputOutputPair<? extends Vector, Double> example)
    {
    	if(debugFlag && count % stepCount == 0 && this.catalogSensitiveMissingSampleGenerator.getMissingSampleSize() > 0) {
    		System.out.println("Example count: " + count);
    		Vector input = example.getInput();
    		Double output = example.getOutput();
    		Double weight = DatasetUtil.getWeight(example);
    		input.forEachEntry((
                    final int index,
                    final double value) ->
            {
            	System.out.println("index, value, weight, output: " + index + "," + value + "," + weight + "," + output);
            });
    	}
    	// WARNING: note example needs countryIndex for this to work properly
    	if(catalogSensitiveMissingSampleGenerator.getMissingSampleSize() > 0) {
	    	final List<InputOutputPair<? extends Vector, Double>> missingSamples =
	        		this.catalogSensitiveMissingSampleGenerator.getMissingSamplesPerUser(example); 
	    	//System.out.println("Negatives size: " +missingSamples.size() );
	    	missingCount = 0;	    	
	    	for (final InputOutputPair<? extends Vector, Double> missingExample : missingSamples)
	        {
	        	update(example.getFirst(), missingExample.getFirst());
	        	if(debugFlag && count % stepCount == 0 && missingCount == 0) {
		    		System.out.println("Example count: " + count);
		    		Vector input = missingExample.getInput();
		    		Double output = missingExample.getOutput();
		    		Double weight = DatasetUtil.getWeight(missingExample);
		    		input.forEachEntry((
		                    final int index,
		                    final double value) ->
		            {
		            	System.out.println("index, value, weight, output: " + index + "," + value + "," + weight + "," + output);
		            });
		    	}
	        	missingCount ++;
	        }	        
    	}
    	count++; 
    }        
            
    @Override
    protected void cleanupAlgorithm()
    {
        this.dataPerList = null;
    }
    
    /**
     * Computes the negative log-likelihood, which is the main part of the 
     * minimization objective. The likelihood looks at all pairs with a 
     * preference in each list in the dataset and then computes the likelihood 
     * of having the pair in the proper order by applying a logistic sigmoid to
     * the difference in scores.
     * 
     * @return 
     *      The negative log likelihood.
     */
    public double computeNegativeLogLikelihood()
    {   
        double sum = 0;
        long pairCount = 0;   
        for (InputOutputPair<? extends Vector, Double> example
            : this.data)
        {
        	if(catalogSensitiveMissingSampleGenerator.getMissingSampleSize() > 0) {
	    	    final List<InputOutputPair<? extends Vector, Double>> missingSamples =
	    	        		this.catalogSensitiveMissingSampleGenerator.getMissingSamplesPerUser(example);
	    	    	
	        	ArrayList<InputOutputPair<? extends Vector, Double>> list = new ArrayList<InputOutputPair<? extends Vector, Double>>();	        	
	        	list.add(0, example);
	        	int missingCount = 0;	    	
		    	for (final InputOutputPair<? extends Vector, Double> missingExample : missingSamples) {
		        
		    		list.add(missingCount+1, missingExample);
		    		missingCount++;
		    	}
	            // First get all the scores and labels for the items in the list.
	            final int listSize = list.size();
	            final double[] scores = new double[listSize];
	            final double[] labels = new double[listSize];
	            for (int i = 0; i < listSize; i++)
	            {
	                final InputOutputPair<? extends Vector, Double> entry = list.get(i);
	                scores[i] = this.result.evaluateAsDouble(entry.getInput());
	                labels[i] = entry.getOutput();
	            }
	            
	            // Now go through all the pairs of items in the list and compute
	            // the log-likelihood of their swap.
	// TODO: In cases where there are lots of tied labels, this loop could be optimized.
	            for (int i = 0; i < listSize; i++)
	            {
	                final double scoreI = scores[i];
	                final double labelI = labels[i];
	                
	                // Here we start with i+1 to only look at unique pairs.
	                for (int j = i + 1; j < listSize; j++)
	                {
	                    final double scoreJ = scores[j];
	                    final double labelJ = labels[j];
	                    
	                    if (labelI > labelJ)
	                    {
	                        // Here is i preferred to j.
	                        sum += Math.log(SigmoidFunction.logistic(scoreI - scoreJ));
	                        pairCount++;
	                    }
	                    else if (labelI < labelJ)
	                    {
	                        // Here j is preferred to i.
	                        sum += Math.log(SigmoidFunction.logistic(scoreJ - scoreI));
	                        pairCount++;
	                    }
	                    // else - Equal labels.
	                }
	            }
	        }
        }
        return -sum / pairCount;
    }
    
    
}
