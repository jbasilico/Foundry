/*
 * File:            StochasticGradientDescentTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.algorithm.IterativeAlgorithm;
import gov.sandia.cognition.algorithm.event.AbstractIterativeAlgorithmListener;
import gov.sandia.cognition.algorithm.initializer.PrototypeInitializer;
import gov.sandia.cognition.learning.algorithm.factor.machine.FactorizationMachine;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.DifferentiableCostFunction;
import gov.sandia.cognition.learning.function.cost.L2RegularizationCostFunction;
import gov.sandia.cognition.learning.function.cost.MeanSquaredErrorCostFunction;
import gov.sandia.cognition.learning.function.cost.SumDifferentiableCostFunction;
import gov.sandia.cognition.learning.performance.MeanSquaredErrorEvaluator;
import gov.sandia.cognition.math.RingAccumulator;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import java.text.DecimalFormat;
import java.text.NumberFormat;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link StochasticGradientDescent}.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class StochasticGradientDescentTest
{
    protected final NumberFormat NUMBER_FORMAT = new DecimalFormat("0.0000");
    protected Random random = new Random(47474747);
    
    /**
     * Creates a new test.
     */
    public StochasticGradientDescentTest()
    {
        super();
    }
    
    /**
     * Test of constructors of class StochasticGradientDescent.
     */
    @Test
    public void testConstructors()
    {
        MeanSquaredErrorCostFunction costFunction = null;
        PrototypeInitializer<FactorizationMachine> initializer = null;
        int maxIterations = StochasticGradientDescent.DEFAULT_MAX_ITERATIONS;
        double learningRate = StochasticGradientDescent.DEFAULT_LEARNING_RATE;
        double minChange = StochasticGradientDescent.DEFAULT_MIN_CHANGE;
        StochasticGradientDescent<Vector, Double, Collection<? extends InputOutputPair<? extends Vector, Double>>, FactorizationMachine> instance = 
            new StochasticGradientDescent<>();
        
        assertSame(costFunction, instance.getCostFunction());
        assertSame(initializer, instance.getInitializer());
        assertEquals(maxIterations, instance.getMaxIterations());
        assertEquals(learningRate, instance.getLearningRate(), 0.0);
        assertEquals(minChange, instance.getMinChange(), 0.0);
        
        costFunction = new MeanSquaredErrorCostFunction();
        initializer = new PrototypeInitializer<>();
        maxIterations = this.random.nextInt(100);
        learningRate = this.random.nextDouble();
        minChange = this.random.nextDouble();
        Random random = new Random();
        instance = new StochasticGradientDescent<Vector, Double, Collection<? extends InputOutputPair<? extends Vector, Double>>, FactorizationMachine>(
            costFunction, initializer, maxIterations, learningRate, minChange, random);
        assertSame(costFunction, instance.getCostFunction());
        assertSame(initializer, instance.getInitializer());
        assertEquals(maxIterations, instance.getMaxIterations());
        assertEquals(learningRate, instance.getLearningRate(), 0.0);
        assertEquals(minChange, instance.getMinChange(), 0.0);
    }
    
    /**
     * Test of learn method, of class StochasticGradientDescent.
     */
    @Test
    public void testLearn()
    {
        fail("The test case is a prototype.");
    }
    
    @Test
    public void testLearnFM()
    {
int n = 400;
        int d = 5;
        int k = 0;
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
        
        
        FactorizationMachine initial = new FactorizationMachine(d, k);
        StochasticGradientDescent<Vector, Double, Collection<? extends InputOutputPair<? extends Vector, Double>>, FactorizationMachine> instance =
            new StochasticGradientDescent<>();
        
// TODO: This is just a temporary hack. Maybe try something that doesn't need a custom one.
        SumDifferentiableCostFunction<FactorizationMachine, Collection<? extends InputOutputPair<? extends Vector, Double>>, DifferentiableCostFunction<? super FactorizationMachine, ? super Collection<? extends InputOutputPair<? extends Vector, Double>>>>
            costFunction = new SumDifferentiableCostFunction<>();
        
        costFunction.getCostFunctions().add(new L2RegularizationCostFunction(0.01));
        costFunction.getCostFunctions().add(new DifferentiableCostFunction<FactorizationMachine, Collection<? extends InputOutputPair<? extends Vector, Double>>>()
        {
            Collection<? extends InputOutputPair<? extends Vector, Double>> costParameters;
            
            @Override
            public double computeCost(
                final FactorizationMachine function)
            {
                double cost = 0.0;
                for (InputOutputPair<? extends Vector, Double> example : this.costParameters)
                {
                    double predicted = function.evaluate(example.getInput());
                    final double difference = example.getOutput() - predicted;
                    cost += difference * difference;
                }
                return cost / this.costParameters.size();
            }

            @Override
            public Vector computeParameterGradient(
                final FactorizationMachine function)
            {
                final RingAccumulator<Vector> accumulator = new RingAccumulator<>();
                
                for (InputOutputPair<? extends Vector, Double> example : this.costParameters)
                {
                    final Vector input = example.getInput();
                    final double label = example.getOutput();
                    final double prediction = function.evaluateAsDouble(input);
                    final double error = prediction - label;
                    accumulator.accumulate(function.computeParameterGradient(
                        input).scale(2.0 * error));
                }
                
                return accumulator.getMean();
            }

            @Override
            public void setCostParameters(
                Collection<? extends InputOutputPair<? extends Vector, Double>> costParameters)
            {
                this.costParameters = costParameters;            }

            @Override
            public Collection<? extends InputOutputPair<? extends Vector, Double>> getCostParameters()
            {
                return this.costParameters;
            }
        });
        instance.setCostFunction(costFunction);
        instance.setInitial(initial);
        instance.setLearningRate(0.005 / n);
        instance.setMaxIterations(1000);
        instance.setRandom(random);
        
//        instance.addIterativeAlgorithmListener(new IterationMeasurablePerformanceReporter());
        instance.addIterativeAlgorithmListener(new AbstractIterativeAlgorithmListener()
        {

            @Override
            public void stepEnded(IterativeAlgorithm algorithm)
            {         
                @SuppressWarnings("unchecked")
                StochasticGradientDescent<Vector, Double, Collection<? extends InputOutputPair<? extends Vector, Double>>, FactorizationMachine> a = 
                    (StochasticGradientDescent<Vector, Double, Collection<? extends InputOutputPair<? extends Vector, Double>>, FactorizationMachine>) algorithm;
                MeanSquaredErrorEvaluator<Vector> performance =
                    new MeanSquaredErrorEvaluator<Vector>();
                System.out.println("Iteration " + a.getIteration() 
                    + " RMSE: Train: " + NUMBER_FORMAT.format(Math.sqrt(performance.evaluatePerformance(a.getResult(), a.getData())))
                    + " Validation: " + NUMBER_FORMAT.format(Math.sqrt(performance.evaluatePerformance(a.getResult(), testData)))
//                    + " Objective: " + NUMBER_FORMAT.format(a.getObjective())
//                    + " Change: " + NUMBER_FORMAT.format(a.getTotalChange())
//                    + " Error: " + NUMBER_FORMAT.format(Math.sqrt(a.getTotalError() / a.getData().size()))
//                    + " Regularization: " + NUMBER_FORMAT.format(a.getRegularizationPenalty())
                );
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
     * Test of getResult method, of class StochasticGradientDescent.
     */
    @Test
    public void testGetResult()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getLearningRate method, of class StochasticGradientDescent.
     */
    @Test
    public void testGetLearningRate()
    {
        this.testSetLearningRate();
    }

    /**
     * Test of setLearningRate method, of class StochasticGradientDescent.
     */
    @Test
    public void testSetLearningRate()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getMinChange method, of class StochasticGradientDescent.
     */
    @Test
    public void testGetMinChange()
    {
        this.testSetMinChange();
    }

    /**
     * Test of setMinChange method, of class StochasticGradientDescent.
     */
    @Test
    public void testSetMinChange()
    {
        fail("The test case is a prototype.");
    }

    /**
     * Test of getRandom method, of class StochasticGradientDescent.
     */
    @Test
    public void testGetRandom()
    {
        this.testSetRandom();
    }

    /**
     * Test of setRandom method, of class StochasticGradientDescent.
     */
    @Test
    public void testSetRandom()
    {
        fail("The test case is a prototype.");
    }
    
}
