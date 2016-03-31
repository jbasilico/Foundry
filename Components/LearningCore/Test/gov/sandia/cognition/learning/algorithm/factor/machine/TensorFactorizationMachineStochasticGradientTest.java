/*
 * File:            TensorFactorizationMachineStochasticGradientTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.algorithm.IterativeAlgorithm;
import gov.sandia.cognition.algorithm.event.AbstractIterativeAlgorithmListener;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.performance.MeanSquaredErrorEvaluator;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import java.text.DecimalFormat;
import java.text.NumberFormat;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link TensorFactorizationMachineStochasticGradient}.
 * 
 * @author  Justin Basilico
 * @since   3.4.4
 */
public class TensorFactorizationMachineStochasticGradientTest
    extends Object
{
    
    protected final NumberFormat NUMBER_FORMAT = new DecimalFormat("0.0000");
    protected Random random = new Random(47474747);
    
    /**
     * Creates a new test.
     */
    public TensorFactorizationMachineStochasticGradientTest()
    {
        super();
    }

    /**
     * Test of constructors of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testConstructors()
    {
        fail("The test case is a prototype.");
    }
    
    
    /**
     * Test of learn method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testLearn2Way()
    {
        
        int n = 400;
        int d = 5;
        int k2 = 2;
        FactorizationMachine actual = 
            new FactorizationMachine(d, k2);
        actual.setBias(this.random.nextGaussian() * 10.0);
        actual.setWeights(VectorFactory.getDenseDefault().createUniformRandom(d,
            -1.0, 1.0, this.random));
        actual.setFactors(MatrixFactory.getDenseDefault().createUniformRandom(k2,
            d, -1.0, 1.0, this.random));
        
        
        int trainSize = n;
        int testSize = n;
        int totalSize = trainSize + testSize;
        List<InputOutputPair<Vector, Double>> trainData = new ArrayList<>();
        final List<InputOutputPair<Vector, Double>> testData = new ArrayList<>();
        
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
        
        int[] factorCounts = { k2 };
        double biasRegularization = 0.0;
        double weightRegularization = 0.01;
        double[] factorRegularization = { 0.1 };
        double learningRate = 0.00005;
        double[] seedScalePerWay = { 0.2 };
        int maxIterations = 1000;
        
        TensorFactorizationMachineStochasticGradient instance =
            new TensorFactorizationMachineStochasticGradient(factorCounts,
                biasRegularization, weightRegularization, factorRegularization,
                learningRate, seedScalePerWay, maxIterations, random);

//        instance.addIterativeAlgorithmListener(new IterationMeasurablePerformanceReporter());
        instance.addIterativeAlgorithmListener(new AbstractIterativeAlgorithmListener()
        {

            @Override
            public void stepEnded(IterativeAlgorithm algorithm)
            {
                final TensorFactorizationMachineStochasticGradient a = (TensorFactorizationMachineStochasticGradient) algorithm;
                MeanSquaredErrorEvaluator<Vector> performance =
                    new MeanSquaredErrorEvaluator<>();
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
        TensorFactorizationMachine result = instance.learn(trainData);
        assertEquals(d, result.getInputDimensionality());
        assertEquals(2, result.getMaxWay());
        assertEquals(k2, result.getFactorCount(2));
        
        System.out.println(actual.getBias());
        System.out.println(actual.getWeights());
        System.out.println(actual.getFactors());
        
        System.out.println(result.getBias());
        System.out.println(result.getWeights());
        System.out.println(result.getFactors(2));
        
        MeanSquaredErrorEvaluator<Vector> performance =
            new MeanSquaredErrorEvaluator<>();
        System.out.println("RMSE: " + Math.sqrt(performance.evaluatePerformance(result, testData)));
        assertTrue(Math.sqrt(performance.evaluatePerformance(result, testData)) < 0.05);
    }
    
    /**
     * Test of learn method, of class TensorFactorizationMachineStochasticGradient.
     */
//    @Test
    public void testLearn()
    {
        
        int n = 4000;
        int d = 8;
        int k2 = 0;
        int k3 = 2;
        int k4 = 0;
        TensorFactorizationMachine actual = 
            new TensorFactorizationMachine(d, k2, k3, k4);
        actual.setBias(this.random.nextGaussian() * 10.0);
        actual.setWeights(VectorFactory.getDenseDefault().createUniformRandom(d,
            -1.0, 1.0, this.random));
actual.setWeights(null);
        actual.setFactors(2, MatrixFactory.getDenseDefault().createUniformRandom(k2,
            d, -1.0, 1.0, this.random));
        actual.setFactors(3, MatrixFactory.getDenseDefault().createUniformRandom(k3,
            d, -1.0, 1.0, this.random));
        actual.setFactors(4, MatrixFactory.getDenseDefault().createUniformRandom(k4,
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
// TEMP: Trying out what happens if wrong number of ways is used.
//k2 = k3;
//k3 = 0;
        int[] factorCounts = { k2, k3, k4 };
        double biasRegularization = 0.0;
        double weightRegularization = 0.01;
        double[] factorRegularization = { 0.1, 0.1, 0.1 };
        double learningRate = 0.000005;
        double[] seedScalePerWay = { 0.2, 0.1, 0.05 };
        int maxIterations = 5000;
        
        TensorFactorizationMachineStochasticGradient instance =
            new TensorFactorizationMachineStochasticGradient(factorCounts,
                biasRegularization, weightRegularization, factorRegularization,
                learningRate, seedScalePerWay, maxIterations, random);
        
        instance.setWeightsEnabled(actual.hasWay(1));
        
//        instance.addIterativeAlgorithmListener(new IterationMeasurablePerformanceReporter());
        instance.addIterativeAlgorithmListener(new AbstractIterativeAlgorithmListener()
        {

            @Override
            public void algorithmStarted(IterativeAlgorithm algorithm)
            {
                this.evaluate(algorithm);
            }
            
            @Override
            public void stepEnded(IterativeAlgorithm algorithm)
            {
                this.evaluate(algorithm);
            }
            public void evaluate(IterativeAlgorithm algorithm)
            {
                final TensorFactorizationMachineStochasticGradient a = (TensorFactorizationMachineStochasticGradient) algorithm;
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
        TensorFactorizationMachine result = instance.learn(trainData);
        assertEquals(d, result.getInputDimensionality());
        assertEquals(4, result.getMaxWay());
        assertEquals(k2, result.getFactorCount(2));
        assertEquals(k3, result.getFactorCount(3));
        assertEquals(k4, result.getFactorCount(4));
        
        System.out.println(actual.getBias());
        System.out.println(actual.getWeights());
        System.out.println(actual.getFactors(2));
        System.out.println(actual.getFactors(3));
        System.out.println(actual.getFactors(4));
        
        System.out.println(result.getBias());
        System.out.println(result.getWeights());
        System.out.println(result.getFactors(2));
        System.out.println(result.getFactors(3));
        System.out.println(result.getFactors(4));
        
        MeanSquaredErrorEvaluator<Vector> performance =
            new MeanSquaredErrorEvaluator<Vector>();
        System.out.println("RMSE: " + Math.sqrt(performance.evaluatePerformance(result, testData)));
        assertTrue(Math.sqrt(performance.evaluatePerformance(result, testData)) < 0.05);
        
        fail("The test case is a prototype.");
    }

    /**
     * Test of getResult method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetResult()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getTotalChange method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetTotalChange()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getTotalError method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetTotalError()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getRegularizationPenalty method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetRegularizationPenalty()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getObjective method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetObjective()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getPerformance method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetPerformance()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getRandom method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testGetRandom()
    {
        this.testSetRandom();
    }

    /**
     * Test of setRandom method, of class TensorFactorizationMachineStochasticGradient.
     */
    @Test
    public void testSetRandom()
    {
        fail("The test case is a prototype.");
    }
    
}
