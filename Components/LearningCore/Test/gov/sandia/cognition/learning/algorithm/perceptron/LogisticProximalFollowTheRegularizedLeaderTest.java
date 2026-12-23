/*
 * File:            LogisticProximalFollowTheRegularizedLeaderTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.perceptron;

import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.categorization.LinearBinaryCategorizer;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.Vectorizable;
import gov.sandia.cognition.math.matrix.mtj.Vector2;
import gov.sandia.cognition.math.matrix.mtj.Vector3;
import gov.sandia.cognition.statistics.distribution.MultivariateGaussian;
import java.util.ArrayList;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for {@link LogisticProximalFollowTheRegularizedLeader}.
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
public class LogisticProximalFollowTheRegularizedLeaderTest
    extends Object
{

    /** Random number generator to use. */
    protected Random random = new Random(211);

    /**
     * Creates a new test.
     */
    public LogisticProximalFollowTheRegularizedLeaderTest()
    {
        super();
    }

    /**
     * Test of constants of class LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testConstants()
    {
        assertEquals(0.1,
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_LEARNING_RATE,
            0.0);
        assertEquals(1.0,
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_LEARNING_RATE_OFFSET,
            0.0);
        assertEquals(0.0,
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_L1_REGULARIZATION,
            0.0);
        assertEquals(1.0,
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_L2_REGULARIZATION,
            0.0);
    }

    /**
     * Test of constructors of class LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testConstructors()
    {
        LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        assertEquals(
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_LEARNING_RATE,
            instance.getLearningRate(), 0.0);
        assertEquals(
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_LEARNING_RATE_OFFSET,
            instance.getLearningRateOffset(), 0.0);
        assertEquals(
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_L1_REGULARIZATION,
            instance.getL1Regularization(), 0.0);
        assertEquals(
            LogisticProximalFollowTheRegularizedLeader.DEFAULT_L2_REGULARIZATION,
            instance.getL2Regularization(), 0.0);

        instance = new LogisticProximalFollowTheRegularizedLeader(
            0.2, 0.3, 0.4, 0.5);
        assertEquals(0.2, instance.getLearningRate(), 0.0);
        assertEquals(0.3, instance.getLearningRateOffset(), 0.0);
        assertEquals(0.4, instance.getL1Regularization(), 0.0);
        assertEquals(0.5, instance.getL2Regularization(), 0.0);
    }

    /**
     * Test of clone method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testClone()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader(0.2, 0.3, 0.4, 0.5);
        final LogisticProximalFollowTheRegularizedLeader clone =
            (LogisticProximalFollowTheRegularizedLeader) instance.clone();
        assertNotSame(instance, clone);
        assertEquals(0.2, clone.getLearningRate(), 0.0);
        assertEquals(0.3, clone.getLearningRateOffset(), 0.0);
        assertEquals(0.4, clone.getL1Regularization(), 0.0);
        assertEquals(0.5, clone.getL2Regularization(), 0.0);
    }

    /**
     * Test of createInitialLearnedObject method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testCreateInitialLearnedObject()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final LogisticProximalFollowTheRegularizedLeader.Function result =
            instance.createInitialLearnedObject();
        assertNotNull(result);
        assertFalse(result.isInitialized());
        assertNull(result.getWeights());
        assertEquals(0.0, result.getBias(), 0.0);
        assertNotSame(result, instance.createInitialLearnedObject());
    }

    /**
     * Test of update method, of class
     * LogisticProximalFollowTheRegularizedLeader, against a direct
     * implementation of Algorithm 1 in the paper, which treats the bias as an
     * input that is always 1.
     */
    @Test
    public void testUpdateAgainstPaper()
    {
        final int d = 6;
        final double alpha = 0.3;
        final double beta = 0.7;
        final double l1 = 0.05;
        final double l2 = 0.2;
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader(
                alpha, beta, l1, l2);
        final LogisticProximalFollowTheRegularizedLeader.Function result =
            instance.createInitialLearnedObject();
        final LinearBinaryCategorizer real = new LinearBinaryCategorizer(
            VectorFactory.getDenseDefault().createUniformRandom(d, -2, +2,
                this.random), 0.5);

        // The paper's state, with the bias last.
        final double[] z = new double[d + 1];
        final double[] n = new double[d + 1];
        final double[] w = new double[d + 1];
        for (int t = 0; t < 300; t++)
        {
            // Inputs with some zeros, which must not be updated.
            final double[] x = new double[d + 1];
            final Vector input = VectorFactory.getSparseDefault().createVector(
                d);
            for (int i = 0; i < d; i++)
            {
                if (this.random.nextBoolean())
                {
                    x[i] = 2.0 * this.random.nextDouble() - 1.0;
                    input.set(i, x[i]);
                }
            }
            x[d] = 1.0;
            final boolean label = real.evaluate(input)
                != (this.random.nextDouble() < 0.1);

            // Algorithm 1: compute the weights, predict, then update.
            double score = 0.0;
            for (int i = 0; i <= d; i++)
            {
                if (Math.abs(z[i]) <= l1)
                {
                    w[i] = 0.0;
                }
                else
                {
                    w[i] = -1.0 / ((beta + Math.sqrt(n[i])) / alpha + l2)
                        * (z[i] - Math.signum(z[i]) * l1);
                }
                score += w[i] * x[i];
            }
            final double p = 1.0 / (1.0 + Math.exp(-score));
            assertEquals(p, result.evaluateAsProbability(input), 1e-10);
            for (int i = 0; i <= d; i++)
            {
                if (x[i] != 0.0)
                {
                    final double g = (p - (label ? 1.0 : 0.0)) * x[i];
                    final double sigma =
                        (Math.sqrt(n[i] + g * g) - Math.sqrt(n[i])) / alpha;
                    z[i] = z[i] + g - sigma * w[i];
                    n[i] = n[i] + g * g;
                }
            }

            instance.update(result, input, label);
            for (int i = 0; i < d; i++)
            {
                assertEquals(z[i], result.getCumulativeUpdate().get(i), 1e-10);
                assertEquals(n[i], result.getSumSquaredGradients().get(i),
                    1e-10);
            }
            assertEquals(z[d], result.getCumulativeUpdateBias(), 1e-10);
            assertEquals(n[d], result.getSumSquaredGradientsBias(), 1e-10);
        }

        // It learned something: some weights and the bias are nonzero.
        assertTrue(result.getWeights().norm1() > 0.0);
        assertTrue(result.getBias() != 0.0);
    }

    /**
     * Test of update method, of class
     * LogisticProximalFollowTheRegularizedLeader, by hand for the first
     * update.
     */
    @Test
    public void testUpdate()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader(0.1, 1.0, 0.1, 1.0);
        final LogisticProximalFollowTheRegularizedLeader.Function result =
            instance.createInitialLearnedObject();

        // The probability starts at 0.5, so the error is -0.5.
        instance.update(result, new Vector3(2.0, 0.0, -1.0), true);
        assertTrue(result.isInitialized());

        // Element 0: g = -1, n = 1, sigma = 10, z = -1,
        // w = 0.9 / ((1 + 1) / 0.1 + 1).
        // Element 1: an input of zero is not updated.
        // Element 2: g = 0.5, n = 0.25, z = 0.5,
        // w = -0.4 / ((1 + 0.5) / 0.1 + 1).
        // Bias: g = -0.5, n = 0.25, z = -0.5, w = 0.4 / 16.
        assertEquals(new Vector3(-1.0, 0.0, 0.5),
            result.getCumulativeUpdate());
        assertEquals(new Vector3(1.0, 0.0, 0.25),
            result.getSumSquaredGradients());
        assertTrue(new Vector3(0.9 / 21.0, 0.0, -0.4 / 16.0).equals(
            result.getWeights(), 1e-10));
        assertEquals(-0.5, result.getCumulativeUpdateBias(), 0.0);
        assertEquals(0.25, result.getSumSquaredGradientsBias(), 0.0);
        assertEquals(0.4 / 16.0, result.getBias(), 1e-10);

        // Null inputs and outputs are ignored.
        final LogisticProximalFollowTheRegularizedLeader.Function before =
            result.clone();
        instance.update(result, (Vectorizable) null, Boolean.TRUE);
        instance.update(result, new Vector3(1.0, 1.0, 1.0), (Boolean) null);
        assertEquals(before.getWeights(), result.getWeights());
        assertEquals(before.getBias(), result.getBias(), 0.0);
        assertEquals(before.getCumulativeUpdate(),
            result.getCumulativeUpdate());
        assertEquals(before.getSumSquaredGradients(),
            result.getSumSquaredGradients());
    }

    /**
     * Test of update method, of class
     * LogisticProximalFollowTheRegularizedLeader, with L1 regularization large
     * enough to keep every weight at zero.
     */
    @Test
    public void testUpdateL1KeepsWeightsZero()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader(
                0.1, 1.0, 1000.0, 0.0);
        final LogisticProximalFollowTheRegularizedLeader.Function result =
            instance.createInitialLearnedObject();
        for (int i = 0; i < 100; i++)
        {
            final Vector input = VectorFactory.getDenseDefault()
                .createUniformRandom(4, -1.0, 1.0, this.random);
            instance.update(result, input, this.random.nextBoolean());
        }
        assertEquals(0, result.getWeights().countNonZeros());
        assertEquals(0.0, result.getBias(), 0.0);
        assertTrue(result.getSumSquaredGradients().norm1() > 0.0);
    }

    /**
     * Test learning two Gaussian classes whose boundary is away from the
     * origin, which needs the bias.
     */
    @Test
    public void testLearnWithBias()
    {
        final MultivariateGaussian positive = new MultivariateGaussian(2);
        positive.setMean(new Vector2(3.0, 3.0));
        positive.getCovariance().setElement(0, 0, 0.2);
        positive.getCovariance().setElement(1, 1, 2.0);

        final MultivariateGaussian negative = new MultivariateGaussian(2);
        negative.setMean(new Vector2(1.0, 1.0));
        negative.getCovariance().setElement(0, 0, 0.2);
        negative.getCovariance().setElement(1, 1, 2.0);

        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final LogisticProximalFollowTheRegularizedLeader.Function result =
            instance.createInitialLearnedObject();
        int correct = 0;
        final int count = 4000;
        for (int i = 0; i < count; i++)
        {
            final boolean output = this.random.nextBoolean();
            final Vector input = (output ? positive : negative).sample(
                this.random);
            if (result.isInitialized())
            {
                final boolean predicted = result.evaluate(input);
                assertEquals(predicted,
                    result.evaluateAsProbability(input) >= 0.5);
                if (output == predicted)
                {
                    correct++;
                }
            }
            instance.update(result, DefaultInputOutputPair.create(input,
                output));
        }
        final double accuracy = (double) correct / count;
        assertTrue(accuracy >= 0.9);
        assertTrue(result.getBias() < 0.0);
        assertFalse(result.evaluate(new Vector2(1.0, 1.0)));
        assertTrue(result.evaluate(new Vector2(3.0, 3.0)));
    }

    /**
     * Test learning a linearly separable example.
     */
    @Test
    public void testLearnSeparable()
    {
        int d = 10;
        int trainCount = 1000;
        int testCount = 1000;
        LinearBinaryCategorizer real = new LinearBinaryCategorizer(
            VectorFactory.getDenseDefault().createUniformRandom(d, -1, +1,
                this.random), 0.0);

        ArrayList<InputOutputPair<Vector, Boolean>> trainData =
            new ArrayList<>(trainCount);
        for (int i = 0; i < trainCount; i++)
        {
            Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                d, -1, +1, this.random);
            boolean output = real.evaluate(input);
            trainData.add(DefaultInputOutputPair.create(input, output));
        }

        ArrayList<InputOutputPair<Vector, Boolean>> testData =
            new ArrayList<>(testCount);
        for (int i = 0; i < testCount; i++)
        {
            Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                d, -1, +1, this.random);
            boolean actual = real.evaluate(input);
            testData.add(DefaultInputOutputPair.create(input, actual));
        }

        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final LogisticProximalFollowTheRegularizedLeader.Function learned =
            instance.learn(trainData);

        int correctCount = 0;
        int trueCount = 0;
        for (InputOutputPair<Vector, Boolean> example : testData)
        {
            boolean actual = example.getOutput();
            boolean predicted = learned.evaluate(example.getInput());
            if (actual == predicted)
            {
                correctCount++;
            }
            if (predicted)
            {
                trueCount++;
            }
        }
        double accuracy = (double) correctCount / testData.size();
        assertTrue(accuracy >= 0.9);

        // Both labels are predicted.
        assertTrue(trueCount > 0);
        assertTrue(trueCount < testCount);

        double cosine = learned.getWeights().unitVector().cosine(
            real.getWeights().unitVector());
        assertTrue(cosine >= 0.9);
    }

    /**
     * Test of computeWeight method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testComputeWeight()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader(0.5, 1.0, 2.0, 3.0);

        // Within the L1 regularization, the weight is zero.
        assertEquals(0.0, instance.computeWeight(0.0, 4.0), 0.0);
        assertEquals(0.0, instance.computeWeight(2.0, 4.0), 0.0);
        assertEquals(0.0, instance.computeWeight(-2.0, 4.0), 0.0);
        assertEquals(0.0, instance.computeWeight(1.5, 0.0), 0.0);

        // Outside of it, the weight has the opposite sign.
        assertEquals(-3.0 / 9.0, instance.computeWeight(5.0, 4.0), 1e-10);
        assertEquals(3.0 / 9.0, instance.computeWeight(-5.0, 4.0), 1e-10);
    }

    /**
     * Test of computeSigma method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testComputeSigma()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader(0.5, 1.0, 2.0, 3.0);
        assertEquals(0.0, instance.computeSigma(0.0, 0.0), 0.0);
        assertEquals(2.0, instance.computeSigma(0.0, 1.0), 0.0);
        assertEquals(2.0, instance.computeSigma(4.0, 9.0), 0.0);
    }

    /**
     * Test of the clone method, of class
     * LogisticProximalFollowTheRegularizedLeader.Function.
     */
    @Test
    public void testFunctionClone()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final LogisticProximalFollowTheRegularizedLeader.Function function =
            instance.createInitialLearnedObject();
        LogisticProximalFollowTheRegularizedLeader.Function clone =
            function.clone();
        assertNotSame(function, clone);
        assertNull(clone.getWeights());
        assertNull(clone.getCumulativeUpdate());
        assertNull(clone.getSumSquaredGradients());

        instance.update(function, new Vector3(2.0, 0.0, -1.0), true);
        clone = function.clone();
        assertNotSame(function.getWeights(), clone.getWeights());
        assertNotSame(function.getCumulativeUpdate(),
            clone.getCumulativeUpdate());
        assertNotSame(function.getSumSquaredGradients(),
            clone.getSumSquaredGradients());
        assertEquals(function.getWeights(), clone.getWeights());
        assertEquals(function.getBias(), clone.getBias(), 0.0);
        assertEquals(function.getCumulativeUpdate(),
            clone.getCumulativeUpdate());
        assertEquals(function.getSumSquaredGradients(),
            clone.getSumSquaredGradients());
        assertEquals(function.getCumulativeUpdateBias(),
            clone.getCumulativeUpdateBias(), 0.0);
        assertEquals(function.getSumSquaredGradientsBias(),
            clone.getSumSquaredGradientsBias(), 0.0);

        // Updating the original leaves the clone alone.
        instance.update(function, new Vector3(2.0, 1.0, -1.0), false);
        assertFalse(function.getCumulativeUpdate().equals(
            clone.getCumulativeUpdate()));
    }

    /**
     * Test of the initialize method, of class
     * LogisticProximalFollowTheRegularizedLeader.Function.
     */
    @Test
    public void testFunctionInitialize()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final LogisticProximalFollowTheRegularizedLeader.Function function =
            instance.createInitialLearnedObject();
        instance.update(function, new Vector3(2.0, 0.0, -1.0), true);
        assertTrue(function.getSumSquaredGradientsBias() > 0.0);

        function.initialize(4);
        assertTrue(function.isInitialized());
        final Vector zero = VectorFactory.getDenseDefault().createVector(4);
        assertEquals(zero, function.getWeights());
        assertEquals(zero, function.getCumulativeUpdate());
        assertEquals(zero, function.getSumSquaredGradients());
        assertEquals(0.0, function.getBias(), 0.0);
        assertEquals(0.0, function.getCumulativeUpdateBias(), 0.0);
        assertEquals(0.0, function.getSumSquaredGradientsBias(), 0.0);
    }

    /**
     * Test of the evaluateAsProbability method, of class
     * LogisticProximalFollowTheRegularizedLeader.Function.
     */
    @Test
    public void testFunctionEvaluateAsProbability()
    {
        final LogisticProximalFollowTheRegularizedLeader.Function function =
            new LogisticProximalFollowTheRegularizedLeader.Function();
        function.setWeights(new Vector2(1.0, -2.0));
        function.setBias(0.5);
        final Vector input = new Vector2(3.0, 1.0);
        assertEquals(1.5, function.evaluateAsDouble(input), 0.0);
        assertEquals(1.0 / (1.0 + Math.exp(-1.5)),
            function.evaluateAsProbability(input), 1e-10);
        assertTrue(function.evaluate(input));

        // A negative score is a false label with probability under 0.5.
        final Vector other = new Vector2(1.0, 1.0);
        assertEquals(-0.5, function.evaluateAsDouble(other), 0.0);
        assertTrue(function.evaluateAsProbability(other) < 0.5);
        assertFalse(function.evaluate(other));
    }

    /**
     * Test of getLearningRate method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testGetLearningRate()
    {
        this.testSetLearningRate();
    }

    /**
     * Test of setLearningRate method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testSetLearningRate()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final double[] goodValues = { 0.1, 1.0, 0.001, 22.2 };
        for (double value : goodValues)
        {
            instance.setLearningRate(value);
            assertEquals(value, instance.getLearningRate(), 0.0);
        }

        final double[] badValues = { 0.0, -1.0, Double.NaN };
        for (double value : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setLearningRate(value);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(22.2, instance.getLearningRate(), 0.0);
        }
    }

    /**
     * Test of getLearningRateOffset method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testGetLearningRateOffset()
    {
        this.testSetLearningRateOffset();
    }

    /**
     * Test of setLearningRateOffset method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testSetLearningRateOffset()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final double[] goodValues = { 1.0, 0.0, 0.001, 22.2 };
        for (double value : goodValues)
        {
            instance.setLearningRateOffset(value);
            assertEquals(value, instance.getLearningRateOffset(), 0.0);
        }

        final double[] badValues = { -0.1, -1.0, Double.NaN };
        for (double value : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setLearningRateOffset(value);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(22.2, instance.getLearningRateOffset(), 0.0);
        }
    }

    /**
     * Test of getL1Regularization method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testGetL1Regularization()
    {
        this.testSetL1Regularization();
    }

    /**
     * Test of setL1Regularization method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testSetL1Regularization()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final double[] goodValues = { 1.0, 0.0, 0.001, 22.2 };
        for (double value : goodValues)
        {
            instance.setL1Regularization(value);
            assertEquals(value, instance.getL1Regularization(), 0.0);
        }

        final double[] badValues = { -0.1, -1.0, Double.NaN };
        for (double value : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setL1Regularization(value);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(22.2, instance.getL1Regularization(), 0.0);
        }
    }

    /**
     * Test of getL2Regularization method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testGetL2Regularization()
    {
        this.testSetL2Regularization();
    }

    /**
     * Test of setL2Regularization method, of class
     * LogisticProximalFollowTheRegularizedLeader.
     */
    @Test
    public void testSetL2Regularization()
    {
        final LogisticProximalFollowTheRegularizedLeader instance =
            new LogisticProximalFollowTheRegularizedLeader();
        final double[] goodValues = { 1.0, 0.0, 0.001, 22.2 };
        for (double value : goodValues)
        {
            instance.setL2Regularization(value);
            assertEquals(value, instance.getL2Regularization(), 0.0);
        }

        final double[] badValues = { -0.1, -1.0, Double.NaN };
        for (double value : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setL2Regularization(value);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(22.2, instance.getL2Regularization(), 0.0);
        }
    }

}
