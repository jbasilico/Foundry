/*
 * File:            FactorizationMachineStochasticGradientOnlineNegativesTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2013 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.algorithm.IterativeAlgorithm;
import gov.sandia.cognition.algorithm.event.AbstractIterativeAlgorithmListener;
import gov.sandia.cognition.learning.data.DatasetUtil;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.scalar.ClipFunction;
import gov.sandia.cognition.learning.performance.MeanSquaredErrorEvaluator;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorEntry;
import gov.sandia.cognition.math.matrix.VectorFactory;

import java.text.DecimalFormat;
import java.text.NumberFormat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.Test;

import static org.junit.Assert.*;

/**
 * Unit tests for class {@link FactorizationMachineStochasticGradientOnlineNegatives}.
 * 
 * @author  Justin Basilico
 * @since   3.4.0
 */
public class FactorizationMachineStochasticGradientOnlineNegativesTest
    extends Object
{
    protected final NumberFormat NUMBER_FORMAT = new DecimalFormat("0.0000");
    protected Random random = new Random(47474747);
    
    /**
     * Creates a new test.
     */
    public FactorizationMachineStochasticGradientOnlineNegativesTest()
    {
        super();
    }
    
    /**
     * Test of constructors of class FactorizationMachineStochasticGradientOnlineNegatives.
     */
    @Test
    public void testConstructors()
    {
        int factorCount = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_FACTOR_COUNT;
        double learningRate = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_LEARNING_RATE;
        double biasRegularization = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_BIAS_REGULARIZATION;
        double weightRegularization = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_WEIGHT_REGULARIZATION;
        double factorRegularization = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_FACTOR_REGULARIZATION;
        double seedScale = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_SEED_SCALE;
        int maxIterations = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_MAX_ITERATIONS;
        FactorizationMachineStochasticGradientOnlineNegatives instance =
            new FactorizationMachineStochasticGradientOnlineNegatives();
        assertEquals(factorCount, instance.getFactorCount());
        assertEquals(learningRate, instance.getLearningRate(), 0.0);
        assertEquals(biasRegularization, instance.getBiasRegularization(), 0.0);
        assertEquals(weightRegularization, instance.getWeightRegularization(), 0.0);
        assertEquals(factorRegularization, instance.getFactorRegularization(), 0.0);
        assertEquals(seedScale, instance.getSeedScale(), 0.0);
        assertEquals(maxIterations, instance.getMaxIterations());
        assertNotNull(instance.getRandom());
        assertSame(instance.getRandom(), instance.getRandom());
        
        factorCount = 22;
        learningRate = 0.12321;
        biasRegularization = 3.33;
        weightRegularization = 44.44;
        factorRegularization = 555.55;
        seedScale = 0.6;
        maxIterations = 777;
        Random random = new Random();
        instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount,
            learningRate, biasRegularization, weightRegularization, factorRegularization,
            seedScale, maxIterations, random);
        assertEquals(factorCount, instance.getFactorCount());
        assertEquals(biasRegularization, instance.getBiasRegularization(), 0.0);
        assertEquals(weightRegularization, instance.getWeightRegularization(), 0.0);
        assertEquals(factorRegularization, instance.getFactorRegularization(), 0.0);
        assertEquals(seedScale, instance.getSeedScale(), 0.0);
        assertEquals(maxIterations, instance.getMaxIterations());
        assertSame(random, instance.getRandom());
        
        // No negative factor counts.
        boolean exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(-1, learningRate,
                biasRegularization, weightRegularization, factorRegularization,
                seedScale, maxIterations, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
        
        // No zero learning rate.
        exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount, 0,
                biasRegularization, weightRegularization, factorRegularization,
                seedScale, maxIterations, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
        // No negative bias regularization.
        exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount, learningRate,
                -1.0, weightRegularization, factorRegularization,
                seedScale, maxIterations, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
        // No negative weight regularization.
        exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount, learningRate,
                biasRegularization, -1.0, factorRegularization,
                seedScale, maxIterations, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
        // No negative factor regularization.
        exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount, learningRate,
                biasRegularization, weightRegularization, -1.0,
                seedScale, maxIterations, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
        // No negative seed scale.
        exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount, learningRate,
                biasRegularization, weightRegularization, factorRegularization,
                -1.0, maxIterations, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
        // No negative max iterations.
        exceptionThrown = false;
        try
        {
            instance = new FactorizationMachineStochasticGradientOnlineNegatives(factorCount, learningRate,
                biasRegularization, weightRegularization, factorRegularization,
                seedScale, -1, random);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
    }
    
    protected FactorizationMachineStochasticGradientOnlineNegatives createInstance()
    {
        return new FactorizationMachineStochasticGradientOnlineNegatives();
    }
    
    protected CatalogSensitiveMissingSampleGenerator getCatalogSensitiveMissingSampleGeneratorInstance(int missingSampleSize)
    {
    	double missingValue = 0.0;
        double missingSampleWeight = 1.0;
        boolean allowCollisions = false;
        Map<Integer, List<Integer>> countryCatalogMap = new HashMap<Integer, List<Integer>>(2);
        int itemIndexerSize = 10;
        int itemOffset = itemIndexerSize;
        int historyOffset = 0;
        int countryIndexerSize = 2;
        int countryOffset = 2*itemIndexerSize;
        
        List<Integer> a = new ArrayList<Integer>();
        for(int i=0; i<itemIndexerSize; i++) {
        	a.add(i);
        }
        countryCatalogMap.put(0, a);
        
        List<Integer> b = new ArrayList<Integer>();
        for(int i=0; i<itemIndexerSize-1; i++) {
        	b.add(i);
        }
        countryCatalogMap.put(1, b);
        
        CatalogSensitiveMissingSampleGenerator instance = new CatalogSensitiveMissingSampleGenerator(
                missingValue,
                missingSampleWeight,
                missingSampleSize,
                random,
                allowCollisions,
                countryCatalogMap,
                itemOffset,
                itemIndexerSize,
                historyOffset,
                countryIndexerSize,
                countryOffset);
        return instance;
    }
    
    
    /**
     * Test of step method, of class FactorizationMachineStochasticGradientOnlineNegatives.
     * Use online negatives
     */
    @Test
    public void testLearnOnlineNegatives()
    {
        System.out.println("learn");
        int missingSampleSize = 2;
        CatalogSensitiveMissingSampleGenerator samplerInstance = getCatalogSensitiveMissingSampleGeneratorInstance(missingSampleSize);
        
        int n = 20;
        int d = samplerInstance.getCountryIndexerSize() + samplerInstance.getItemIndexerSize()*2;
        int k = 1;
        FactorizationMachine actual = new FactorizationMachine(d, k);
        actual.setBias(10.0 + 10*this.random.nextGaussian());
        actual.setWeights(VectorFactory.getDenseDefault().createUniformRandom(d,
            -1.0, 1.0, this.random));
        actual.setFactors(MatrixFactory.getDenseDefault().createUniformRandom(k,
            d, -1.0, 1.0, this.random));
        
        int trainSize = n;
        int testSize = n;
        int totalSize = trainSize + testSize;
        List<InputOutputPair<Vector, Double>> trainData = new ArrayList<InputOutputPair<Vector, Double>>();
        final List<InputOutputPair<Vector, Double>> testData = new ArrayList<InputOutputPair<Vector, Double>>();
        
        int itemIndex = 0;
        int countryIndex = 0;
        int positiveHistoryItemIndex = 1;
        for (int i = 0; i < totalSize; i++)
        {
        	Vector input = VectorFactory.getSparseDefault().createVector(d);
            input.set(samplerInstance.getHistoryOffset() + positiveHistoryItemIndex, 1.0);
            input.set(samplerInstance.getItemOffset() + itemIndex,1.0);
            itemIndex ++;
            itemIndex %= samplerInstance.getItemIndexerSize();
            input.set(samplerInstance.getCountryOffset() + countryIndex,1.0);
            countryIndex ++;
            countryIndex = countryIndex % samplerInstance.getCountryIndexerSize();
            
            Double label = actual.evaluateAsDouble(input);
            if((label <= 0.0 || itemIndex == positiveHistoryItemIndex) && i < trainSize)
            	continue; // add only training positives since negatives are added online
            final DefaultInputOutputPair<Vector, Double> example =
                DefaultInputOutputPair.create(input, label);
            if (i < trainSize)
            {
                trainData.add(example);
            }
            else
            {
                testData.add(example);
            }
        }
        
        FactorizationMachineStochasticGradientOnlineNegatives instance =
                this.createInstance();
        instance.setBiasEnabled(true);
        instance.setWeightsEnabled(true);
        instance.setFactorCount(k);
        instance.setSeedScale(0.1);
        instance.setBiasRegularization(0.0);
        instance.setWeightRegularization(0.01);
        instance.setFactorRegularization(0.1);
        instance.setLearningRate(0.005);
        instance.setMaxIterations(10);
        instance.setRandom(random);
        instance.setActivationFunction(new ClipFunction(
            Math.min(DatasetUtil.findMinOutput(trainData), DatasetUtil.findMinOutput(testData)),
            Math.max(DatasetUtil.findMaxOutput(trainData), DatasetUtil.findMaxOutput(testData))));
        instance.setCatalogSensitiveMissingSampleGenerator(samplerInstance);
        
        instance.addIterativeAlgorithmListener(new AbstractIterativeAlgorithmListener()
        {

            @Override
            public void stepEnded(IterativeAlgorithm algorithm)
            {
                final FactorizationMachineStochasticGradientOnlineNegatives a = (FactorizationMachineStochasticGradientOnlineNegatives) algorithm;
                MeanSquaredErrorEvaluator<Vector> performance =
                    new MeanSquaredErrorEvaluator<Vector>();
                System.out.println("Iteration " + a.getIteration() 
                    + " RMSE: Train: " + NUMBER_FORMAT.format(Math.sqrt(performance.evaluatePerformance(a.getResult(), a.getData())))
                    + " Validation: " + NUMBER_FORMAT.format(Math.sqrt(performance.evaluatePerformance(a.getResult(), testData)))
                    + " Objective: " + NUMBER_FORMAT.format(a.getObjective())
                    + " Change: " + NUMBER_FORMAT.format(a.getTotalChange())
                    + " Error: " + NUMBER_FORMAT.format(Math.sqrt(a.getTotalError() / a.getData().size()))
                    + " Regularization: " + NUMBER_FORMAT.format(a.getRegularizationPenalty()));
            }
            
        });
        
// TODO: Figure out why this doesn't work sometimes with real factors. Is it just learning rate?
        FactorizationMachine result = instance.learn(trainData);
        assertEquals(d, result.getInputDimensionality());
        assertEquals(k, result.getFactorCount());
        
        System.out.println(actual.getBias());
        System.out.println(actual.getWeights());
        System.out.println(actual.getFactors());
        System.out.println(result.getBias());
        System.out.println(result.getWeights());
        System.out.println(result.getFactors());
        
        MeanSquaredErrorEvaluator<Vector> performance =
            new MeanSquaredErrorEvaluator<Vector>();
        System.out.println("RMSE: " + Math.sqrt(performance.evaluatePerformance(result, testData)));
        assertTrue(Math.sqrt(performance.evaluatePerformance(result, testData)) < 1.15);
    }
    
    /**
     * Test of step method, of class FactorizationMachineStochasticGradientOnlineNegatives.
     * Don't use online negatives
     */
    @Test
    public void testLearn()
    {
        System.out.println("learn");
        int n = 400;
        int d = 5;
        int k = 2;
        FactorizationMachine actual = new FactorizationMachine(d, k);
        actual.setBias(this.random.nextGaussian() * 10.0);
        actual.setWeights(VectorFactory.getDenseDefault().createUniformRandom(d,
            -1.0, 1.0, this.random));
        actual.setFactors(MatrixFactory.getDenseDefault().createUniformRandom(k,
            d, -1.0, 1.0, this.random));
        
        int trainSize = n;
        int testSize = n;
        int totalSize = trainSize + testSize;
        List<InputOutputPair<Vector, Double>> trainData = new ArrayList<InputOutputPair<Vector, Double>>();
        final List<InputOutputPair<Vector, Double>> testData = new ArrayList<InputOutputPair<Vector, Double>>();
        
        for (int i = 0; i < totalSize; i++)
        {
            Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                d, -10.0, 10.0, this.random);
            final DefaultInputOutputPair<Vector, Double> example =
                DefaultInputOutputPair.create(input, actual.evaluateAsDouble(input));
            if (i < trainSize)
            {
                trainData.add(example);
            }
            else
            {
                testData.add(example);
            }
        }
        
//        for (InputOutputPair<Vector, Double> example : trainData)
//        {
//            System.out.print("" + example.getOutput());
//            for (VectorEntry entry : example.getInput())
//            {
//                System.out.print(" " + entry.getIndex() + ":" + entry.getValue());
//            }
//            System.out.println();
//        }
        
        FactorizationMachineStochasticGradientOnlineNegatives instance =
            this.createInstance();
        instance.setBiasEnabled(true);
        instance.setWeightsEnabled(true);
        instance.setFactorCount(k);
        instance.setSeedScale(0.1);
        instance.setBiasRegularization(0.0);
        instance.setWeightRegularization(0.01);
        instance.setFactorRegularization(0.1);
        instance.setLearningRate(0.00005);
        instance.setMaxIterations(1000);
        instance.setRandom(random);
        instance.setActivationFunction(new ClipFunction(
            Math.min(DatasetUtil.findMinOutput(trainData), DatasetUtil.findMinOutput(testData)),
            Math.max(DatasetUtil.findMaxOutput(trainData), DatasetUtil.findMaxOutput(testData))));
        instance.setCatalogSensitiveMissingSampleGenerator(getCatalogSensitiveMissingSampleGeneratorInstance(0));
//        instance.addIterativeAlgorithmListener(new IterationMeasurablePerformanceReporter());
        instance.addIterativeAlgorithmListener(new AbstractIterativeAlgorithmListener()
        {
//            @Override
//            public void algorithmStarted(IterativeAlgorithm algorithm)
//            {
//                ((FactorizationMachineStochasticGradientOnlineNegatives) algorithm).getResult().setFactors(
//                    MatrixFactory.getDenseDefault().copyArray(
//                        new double[][]
//                        {
//                            { -0.1201016261284642, -0.06062434870539421, 0.06757668965424421, 0.026491448013935683, -0.00037904759494807581 },
//                            { -0.021209459536853843, -0.021697366328492208, -0.073465046363568196, 0.1543303040794223, -0.11537419120183941 }
//                        }));
//            }

            
            @Override
            public void stepEnded(IterativeAlgorithm algorithm)
            {
                final FactorizationMachineStochasticGradientOnlineNegatives a = (FactorizationMachineStochasticGradientOnlineNegatives) algorithm;
                MeanSquaredErrorEvaluator<Vector> performance =
                    new MeanSquaredErrorEvaluator<Vector>();
                System.out.println("Iteration " + a.getIteration() 
                    + " RMSE: Train: " + NUMBER_FORMAT.format(Math.sqrt(performance.evaluatePerformance(a.getResult(), a.getData())))
                    + " Validation: " + NUMBER_FORMAT.format(Math.sqrt(performance.evaluatePerformance(a.getResult(), testData)))
                    + " Objective: " + NUMBER_FORMAT.format(a.getObjective())
                    + " Change: " + NUMBER_FORMAT.format(a.getTotalChange())
                    + " Error: " + NUMBER_FORMAT.format(Math.sqrt(a.getTotalError() / a.getData().size()))
                    + " Regularization: " + NUMBER_FORMAT.format(a.getRegularizationPenalty()));
            }
            
        });
        
// TODO: Figure out why this doesn't work sometimes with real factors. Is it just learning rate?
        FactorizationMachine result = instance.learn(trainData);
        assertEquals(d, result.getInputDimensionality());
        assertEquals(k, result.getFactorCount());
        
        System.out.println(actual.getBias());
        System.out.println(actual.getWeights());
        System.out.println(actual.getFactors());
        System.out.println(result.getBias());
        System.out.println(result.getWeights());
        System.out.println(result.getFactors());
        
        MeanSquaredErrorEvaluator<Vector> performance =
            new MeanSquaredErrorEvaluator<Vector>();
        System.out.println("RMSE: " + Math.sqrt(performance.evaluatePerformance(result, testData)));
        assertTrue(Math.sqrt(performance.evaluatePerformance(result, testData)) < 0.05);
    }

    /**
     * Test of getLearningRate method, of class FactorizationMachineStochasticGradientOnlineNegatives.
     */
    @Test
    public void testGetLearningRate()
    {
        this.testSetLearningRate();
    }

    /**
     * Test of setLearningRate method, of class FactorizationMachineStochasticGradientOnlineNegatives.
     */
    @Test
    public void testSetLearningRate()
    {
        double learningRate = FactorizationMachineStochasticGradientOnlineNegatives.DEFAULT_LEARNING_RATE;
        FactorizationMachineStochasticGradientOnlineNegatives instance =
            new FactorizationMachineStochasticGradientOnlineNegatives();
        assertEquals(learningRate, instance.getLearningRate(), 0.0);
        
        learningRate = 0.2;
        instance.setLearningRate(learningRate);
        assertEquals(learningRate, instance.getLearningRate(), 0.0);
        
        double[] badValues = {0.0, -0.1, -2.2, Double.NaN };
        for (double badValue : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setLearningRate(badValue);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(learningRate, instance.getLearningRate(), 0.0);
        }
    }
    
}