/*
 * File:            StochasticGradientDescentTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.algorithm.initializer.PrototypeInitializer;
import gov.sandia.cognition.learning.algorithm.factor.machine.FactorizationMachine;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.DifferentiableCostFunction;
import gov.sandia.cognition.learning.function.cost.L2RegularizationCostFunction;
import gov.sandia.cognition.learning.function.cost.SumDifferentiableCostFunction;
import gov.sandia.cognition.learning.function.loss.AbsoluteErrorLoss;
import gov.sandia.cognition.learning.function.loss.RegressionLossFunction;
import gov.sandia.cognition.learning.function.loss.SquaredErrorLoss;
import gov.sandia.cognition.learning.performance.MeanSquaredErrorEvaluator;
import gov.sandia.cognition.math.RingAccumulator;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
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
        L2RegularizationCostFunction costFunction = null;
        PrototypeInitializer<FactorizationMachine> initializer = null;
        int maxIterations = StochasticGradientDescent.DEFAULT_MAX_ITERATIONS;
        double learningRate = StochasticGradientDescent.DEFAULT_LEARNING_RATE;
        double minChange = StochasticGradientDescent.DEFAULT_MIN_CHANGE;
        StochasticGradientDescent<Vector, Double,
            Collection<? extends InputOutputPair<? extends Vector, Double>>,
            FactorizationMachine> instance =
            new StochasticGradientDescent<>();
        
        assertSame(costFunction, instance.getCostFunction());
        assertSame(initializer, instance.getInitializer());
        assertEquals(maxIterations, instance.getMaxIterations());
        assertEquals(learningRate, instance.getLearningRate(), 0.0);
        assertEquals(minChange, instance.getMinChange(), 0.0);
        
        costFunction = new L2RegularizationCostFunction();
        initializer = new PrototypeInitializer<>();
        maxIterations = 1 + this.random.nextInt(100);
        learningRate = this.random.nextDouble();
        minChange = this.random.nextDouble();

        instance = new StochasticGradientDescent<>(costFunction, initializer,
            maxIterations, learningRate, minChange, this.random);
        assertSame(this.random, instance.getRandom());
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
        final StochasticGradientDescent<Vector, Double,
            List<InputOutputPair<Vector, Double>>, FactorizationMachine>
            learner = new StochasticGradientDescent<>();
        learner.setRandom(this.random);
        assertSame(this.random, learner.getRandom());
        assertNull(learner.getResult());
        final FactorizationMachine initial = new FactorizationMachine(1, 0);
        learner.setInitial(initial);
        learner.setLearningRate(0.5);
        learner.setMinChange(1.0);
        learner.setCostFunction(new ScalarCost(SquaredErrorLoss.getInstance()));
        final List<InputOutputPair<Vector, Double>> data =
            Collections.singletonList(DefaultInputOutputPair.create(
                VectorFactory.getDefault().copyValues(0.0), 2.0));
        final FactorizationMachine model = learner.learn(data);
        assertSame(model, learner.getResult());
        assertEquals(1.0, model.getBias(), 0.0);
        assertEquals(1, learner.getIteration());
        assertEquals(0.0, initial.getBias(), 0.0);
        learner.setCostFunction(
            new ScalarCost(AbsoluteErrorLoss.getInstance()));
        assertEquals(0.5, learner.learn(data).getBias(), 0.0);
        assertNull(learner.learn(Collections.emptyList()));
        assertNull(learner.getResult());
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
        int trainSize = n;
        int testSize = n;
        int totalSize = trainSize + testSize;
        final List<InputOutputPair<Vector, Double>> trainData =
            new ArrayList<>(trainSize);
        final List<InputOutputPair<Vector, Double>> testData =
            new ArrayList<>(testSize);
        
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
        StochasticGradientDescent<Vector, Double,
            Collection<? extends InputOutputPair<? extends Vector, Double>>,
            FactorizationMachine> instance =
            new StochasticGradientDescent<>();
        
        // Half squared error halves both the loss and its gradient.
        // Halve the penalty and double the step to preserve the same update.
        instance.setCostFunction(new SumDifferentiableCostFunction<>(
            new L2RegularizationCostFunction(0.005),
            new ScalarCost(SquaredErrorLoss.getInstance())));
        instance.setInitial(initial);
        instance.setLearningRate(0.01 / n);
        instance.setMaxIterations(1000);
        instance.setRandom(random);
        
        assertSame(random, instance.getRandom());
        final FactorizationMachine result = instance.learn(trainData);
        assertEquals(d, result.getInputDimensionality());
        assertEquals(k, result.getFactorCount());
        final MeanSquaredErrorEvaluator<Vector> performance =
            new MeanSquaredErrorEvaluator<>();
        assertTrue(Math.sqrt(performance.evaluatePerformance(
            result, testData)) < 0.05);
    }

    /** A negative threshold cannot represent a change in norm. */
    @Test(expected = IllegalArgumentException.class)
    public void testNegativeMinChange()
    {
        new StochasticGradientDescent<>().setMinChange(-1.0);
    }

    /** NaN would silently end learning after one pass. */
    @Test(expected = IllegalArgumentException.class)
    public void testNaNMinChange()
    {
        new StochasticGradientDescent<>().setMinChange(Double.NaN);
    }

    /** A zero learning rate cannot update the parameters. */
    @Test(expected = IllegalArgumentException.class)
    public void testZeroLearningRate()
    {
        new StochasticGradientDescent<>().setLearningRate(0.0);
    }

    /** Adapts scalar loss to the collection contract for this test. */
    private static class ScalarCost
        implements DifferentiableCostFunction<
            ParameterGradientEvaluator<Vector, Double, Vector>,
            Collection<? extends InputOutputPair<? extends Vector, Double>>>
    {
        /** Loss applied independently to each prediction. */
        private final RegressionLossFunction loss;

        /** Examples supplied by the learner. */
        private Collection<? extends InputOutputPair<? extends Vector, Double>>
            data;

        /** Creates a cost using the given scalar loss. */
        ScalarCost(
            final RegressionLossFunction loss)
        {
            this.loss = loss;
        }

        @Override
        public double computeCost(
            final ParameterGradientEvaluator<Vector, Double, Vector> model)
        {
            double sum = 0.0;
            for (InputOutputPair<? extends Vector, Double> pair : this.data)
            {
                sum += this.loss.evaluate(model.evaluate(pair.getInput()),
                    pair.getOutput());
            }
            return sum / this.data.size();
        }

        @Override
        public Vector computeParameterGradient(
            final ParameterGradientEvaluator<Vector, Double, Vector> model)
        {
            final RingAccumulator<Vector> sum = new RingAccumulator<>();
            for (InputOutputPair<? extends Vector, Double> pair : this.data)
            {
                final Vector input = pair.getInput();
                final double derivative = this.loss.differentiate(
                    model.evaluate(input), pair.getOutput());
                sum.accumulate(model.computeParameterGradient(input)
                    .scale(derivative));
            }
            return sum.getMean();
        }

        @Override
        public void setCostParameters(
            final Collection<? extends InputOutputPair<? extends Vector,
                Double>> data)
        {
            this.data = data;
        }

        @Override
        public Collection<? extends InputOutputPair<? extends Vector, Double>>
            getCostParameters()
        {
            return this.data;
        }
    }
}
