/*
 * File:            SoftConfidenceWeightedTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.confidence;

import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.categorization.DefaultConfidenceWeightedBinaryCategorizer;
import gov.sandia.cognition.learning.function.categorization.LinearBinaryCategorizer;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.Vectorizable;
import gov.sandia.cognition.math.matrix.mtj.Vector2;
import gov.sandia.cognition.statistics.distribution.MultivariateGaussian;
import gov.sandia.cognition.statistics.distribution.UnivariateGaussian;
import java.util.ArrayList;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for {@link SoftConfidenceWeighted}.
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
public class SoftConfidenceWeightedTest
    extends Object
{

    /** Random number generator to use. */
    protected Random random = new Random(211);

    /**
     * Creates a new test.
     */
    public SoftConfidenceWeightedTest()
    {
        super();
    }

    /**
     * Creates one instance of each variant of the algorithm.
     *
     * @return
     *      One instance of each variant, with default parameters.
     */
    protected SoftConfidenceWeighted[] createInstances()
    {
        return new SoftConfidenceWeighted[] {
            new SoftConfidenceWeighted.LinearSoftMargin(),
            new SoftConfidenceWeighted.QuadraticSoftMargin() };
    }

    /**
     * Test of constants of class SoftConfidenceWeighted.
     */
    @Test
    public void testConstants()
    {
        assertEquals(1.0, SoftConfidenceWeighted.DEFAULT_AGGRESSIVENESS, 0.0);
        assertEquals(0.75, SoftConfidenceWeighted.DEFAULT_CONFIDENCE, 0.0);
    }

    /**
     * Test of constructors of class SoftConfidenceWeighted.
     */
    @Test
    public void testConstructors()
    {
        double aggressiveness = SoftConfidenceWeighted.DEFAULT_AGGRESSIVENESS;
        double confidence = SoftConfidenceWeighted.DEFAULT_CONFIDENCE;
        SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.LinearSoftMargin();
        assertEquals(aggressiveness, instance.getAggressiveness(), 0.0);
        assertEquals(confidence, instance.getConfidence(), 0.0);

        instance = new SoftConfidenceWeighted.QuadraticSoftMargin();
        assertEquals(aggressiveness, instance.getAggressiveness(), 0.0);
        assertEquals(confidence, instance.getConfidence(), 0.0);

        aggressiveness = 12.2;
        confidence = 0.999;
        instance = new SoftConfidenceWeighted.LinearSoftMargin(
            aggressiveness, confidence);
        assertEquals(aggressiveness, instance.getAggressiveness(), 0.0);
        assertEquals(confidence, instance.getConfidence(), 0.0);

        instance = new SoftConfidenceWeighted.QuadraticSoftMargin(
            aggressiveness, confidence);
        assertEquals(aggressiveness, instance.getAggressiveness(), 0.0);
        assertEquals(confidence, instance.getConfidence(), 0.0);
    }

    /**
     * Test of clone method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testClone()
    {
        final SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.QuadraticSoftMargin(3.4, 0.6);
        final SoftConfidenceWeighted clone =
            (SoftConfidenceWeighted) instance.clone();
        assertNotSame(instance, clone);
        assertSame(instance.getClass(), clone.getClass());
        assertEquals(3.4, clone.getAggressiveness(), 0.0);
        assertEquals(0.6, clone.getConfidence(), 0.0);
        assertEquals(instance.getPhi(), clone.getPhi(), 0.0);
    }

    /**
     * Test of createInitialLearnedObject method, of class
     * SoftConfidenceWeighted.
     */
    @Test
    public void testCreateInitialLearnedObject()
    {
        for (SoftConfidenceWeighted instance : this.createInstances())
        {
            DefaultConfidenceWeightedBinaryCategorizer result =
                instance.createInitialLearnedObject();
            assertNotNull(result);
            assertNull(result.getMean());
            assertNull(result.getCovariance());
            assertNotSame(result, instance.createInitialLearnedObject());
        }
    }

    /**
     * Test of update method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testUpdate()
    {
        for (SoftConfidenceWeighted instance : this.createInstances())
        {
            DefaultConfidenceWeightedBinaryCategorizer result =
                instance.createInitialLearnedObject();
            assertNull(result.getMean());
            assertNull(result.getCovariance());
            assertEquals(0.0, result.getBias(), 0.0);

            Vector input = new Vector2(2.0, 3.0);
            Boolean output = true;
            instance.update(result, DefaultInputOutputPair.create(input,
                output));
            assertEquals(output, result.evaluate(input));

            input = new Vector2(4.0, 4.0);
            output = true;
            instance.update(result, DefaultInputOutputPair.create(input,
                output));
            assertEquals(output, result.evaluate(input));

            input = new Vector2(1.0, 1.0);
            output = false;
            instance.update(result, DefaultInputOutputPair.create(input,
                output));
            assertEquals(output, result.evaluate(input));

            input = new Vector2(1.0, 1.0);
            output = false;
            instance.update(result, DefaultInputOutputPair.create(input,
                output));
            assertEquals(output, result.evaluate(input));

            input = new Vector2(2.0, 3.0);
            output = true;
            instance.update(result, DefaultInputOutputPair.create(input,
                output));
            assertEquals(output, result.evaluate(input));

            // Null inputs and outputs are ignored.
            final Vector mean = result.getMean().clone();
            final Matrix covariance = result.getCovariance().clone();
            instance.update(result, (Vectorizable) null, Boolean.TRUE);
            instance.update(result, input, (Boolean) null);
            assertEquals(mean, result.getMean());
            assertEquals(covariance, result.getCovariance());

            result = instance.createInitialLearnedObject();

            MultivariateGaussian positive = new MultivariateGaussian(2);
            positive.setMean(new Vector2(1.0, 1.0));
            positive.getCovariance().setElement(0, 0, 0.2);
            positive.getCovariance().setElement(1, 1, 2.0);

            MultivariateGaussian negative = new MultivariateGaussian(2);
            negative.setMean(new Vector2(-1.0, -1.0));
            negative.getCovariance().setElement(0, 0, 0.2);
            negative.getCovariance().setElement(1, 1, 2.0);

            int correct = 0;
            int count = 4000;
            for (int i = 0; i < count; i++)
            {
                output = this.random.nextBoolean();
                input = (output ? positive : negative).sample(this.random);

                double prediction = result.evaluateAsDouble(input);

                assertEquals(prediction >= 0.0,
                    result.evaluateAsBernoulli(input).getP() >= 0.5);

                if (output == (prediction >= 0.0))
                {
                    correct++;
                }

                instance.update(result, DefaultInputOutputPair.create(input,
                    output));
            }
            double accuracy = (double) correct / count;
            assertTrue(accuracy >= 0.98);
        }
    }

    /**
     * Test of update method, of class SoftConfidenceWeighted, with an input
     * of all zeros, which has no loss and so must not change the model.
     */
    @Test
    public void testUpdateZeroInput()
    {
        for (SoftConfidenceWeighted instance : this.createInstances())
        {
            final DefaultConfidenceWeightedBinaryCategorizer result =
                instance.createInitialLearnedObject();
            instance.update(result, new Vector2(2.0, 3.0), true);
            final Vector mean = result.getMean().clone();
            final Matrix covariance = result.getCovariance().clone();

            instance.update(result, new Vector2(0.0, 0.0), true);
            instance.update(result, new Vector2(0.0, 0.0), false);
            assertEquals(mean, result.getMean());
            assertEquals(covariance, result.getCovariance());
        }
    }

    /**
     * Test of update method, of class SoftConfidenceWeighted, on whether it
     * updates: when the margin is less than phi standard deviations of the
     * margin, even if it is more than one, and not otherwise.
     */
    @Test
    public void testUpdateWhenLossIsPositive()
    {
        for (SoftConfidenceWeighted instance : this.createInstances())
        {
            // The margin is 2 and its standard deviation is 2, so with a
            // confidence of 0.9 (phi of about 1.28) the loss is positive.
            instance.setConfidence(0.9);
            final DefaultConfidenceWeightedBinaryCategorizer result =
                instance.createInitialLearnedObject();
            result.setMean(new Vector2(2.0, 0.0));
            result.setCovariance(MatrixFactory.getDenseDefault().createIdentity(
                2, 2).scale(4.0));
            final Vector input = new Vector2(1.0, 0.0);
            final double alpha = instance.calculateAlpha(2.0, 4.0);
            final double beta = instance.calculateBeta(4.0, alpha);
            assertTrue(alpha > 0.0);
            assertTrue(beta > 0.0);

            instance.update(result, input, true);
            assertEquals(new Vector2(2.0 + 4.0 * alpha, 0.0),
                result.getMean());
            assertEquals(4.0 - 16.0 * beta,
                result.getCovariance().getElement(0, 0), 1e-10);
            assertEquals(4.0, result.getCovariance().getElement(1, 1), 0.0);

            // With a confidence of 0.75 (phi of about 0.67) there is no loss.
            instance.setConfidence(0.75);
            result.setMean(new Vector2(2.0, 0.0));
            result.setCovariance(MatrixFactory.getDenseDefault().createIdentity(
                2, 2).scale(4.0));
            instance.update(result, input, true);
            assertEquals(new Vector2(2.0, 0.0), result.getMean());
            assertEquals(MatrixFactory.getDenseDefault().createIdentity(
                2, 2).scale(4.0), result.getCovariance());

            // A wrong prediction is always updated, in the right direction.
            instance.update(result, input, false);
            assertTrue(result.getMean().getElement(0) < 2.0);
        }
    }

    /**
     * Test of calculateAlpha method, of class
     * SoftConfidenceWeighted.LinearSoftMargin, against the paper's formula.
     */
    @Test
    public void testCalculateAlphaLinearSoftMargin()
    {
        final SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.LinearSoftMargin(100.0, 0.8);
        final double phi = instance.getPhi();
        final double psi = 1.0 + phi * phi / 2.0;
        final double zeta = 1.0 + phi * phi;
        for (int i = 0; i < 100; i++)
        {
            final double m = 4.0 * this.random.nextDouble() - 2.0;
            final double v = 4.0 * this.random.nextDouble() + 0.01;
            final double expected = Math.min(100.0, Math.max(0.0,
                (1.0 / (v * zeta)) * (-m * psi + Math.sqrt(
                m * m * Math.pow(phi, 4) / 4.0 + v * phi * phi * zeta))));
            assertEquals(expected, instance.calculateAlpha(m, v), 1e-10);
        }

        // The aggressiveness caps alpha.
        instance.setAggressiveness(0.01);
        assertEquals(0.01, instance.calculateAlpha(-1.0, 1.0), 0.0);

        // There is no step when the loss is zero.
        assertEquals(0.0, instance.calculateAlpha(phi * 2.0 + 0.1, 4.0), 0.0);
    }

    /**
     * Test of calculateAlpha method, of class
     * SoftConfidenceWeighted.QuadraticSoftMargin, against the paper's
     * formula.
     */
    @Test
    public void testCalculateAlphaQuadraticSoftMargin()
    {
        final double aggressiveness = 0.7;
        final SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.QuadraticSoftMargin(
                aggressiveness, 0.8);
        final double phi = instance.getPhi();
        for (int i = 0; i < 100; i++)
        {
            final double m = 4.0 * this.random.nextDouble() - 2.0;
            final double v = 4.0 * this.random.nextDouble() + 0.01;
            final double n = v + 1.0 / (2.0 * aggressiveness);
            final double gamma = phi * Math.sqrt(phi * phi * m * m * v * v
                + 4.0 * n * v * (n + v * phi * phi));
            final double expected = Math.max(0.0,
                (-(2.0 * m * n + phi * phi * m * v) + gamma)
                / (2.0 * (n * n + n * v * phi * phi)));
            assertEquals(expected, instance.calculateAlpha(m, v), 1e-10);
        }

        // There is no step when the loss is zero.
        assertEquals(0.0, instance.calculateAlpha(phi * 2.0 + 0.1, 4.0), 0.0);
    }

    /**
     * Test of calculateBeta method, of class SoftConfidenceWeighted, against
     * the paper's formula.
     */
    @Test
    public void testCalculateBeta()
    {
        for (SoftConfidenceWeighted instance : this.createInstances())
        {
            final double phi = instance.getPhi();
            for (int i = 0; i < 100; i++)
            {
                final double alpha = 2.0 * this.random.nextDouble();
                final double v = 4.0 * this.random.nextDouble() + 0.01;
                final double u = 0.25 * Math.pow(-alpha * v * phi
                    + Math.sqrt(alpha * alpha * v * v * phi * phi + 4.0 * v),
                    2.0);
                final double expected =
                    alpha * phi / (Math.sqrt(u) + v * alpha * phi);
                assertEquals(expected, instance.calculateBeta(v, alpha),
                    1e-10);
            }
            assertEquals(0.0, instance.calculateBeta(1.0, 0.0), 0.0);
        }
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

        for (SoftConfidenceWeighted instance : this.createInstances())
        {
            DefaultConfidenceWeightedBinaryCategorizer learned =
                instance.learn(trainData);

            int correctCount = 0;
            for (InputOutputPair<Vector, Boolean> example : testData)
            {
                boolean actual = example.getOutput();
                boolean predicted = learned.evaluate(example.getInput());
                if (actual == predicted)
                {
                    correctCount++;
                }
            }
            double accuracy = (double) correctCount / testData.size();
            assertTrue(accuracy >= 0.95);

            double cosine = learned.getMean().unitVector().cosine(
                real.getWeights().unitVector());
            assertTrue(cosine >= 0.95);
        }
    }

    /**
     * Test of getAggressiveness method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testGetAggressiveness()
    {
        this.testSetAggressiveness();
    }

    /**
     * Test of setAggressiveness method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testSetAggressiveness()
    {
        final SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.LinearSoftMargin();
        assertEquals(SoftConfidenceWeighted.DEFAULT_AGGRESSIVENESS,
            instance.getAggressiveness(), 0.0);

        final double[] goodValues = { 1.0, 0.001, 22.2, Double.MAX_VALUE };
        for (double value : goodValues)
        {
            instance.setAggressiveness(value);
            assertEquals(value, instance.getAggressiveness(), 0.0);
        }

        final double[] badValues = { 0.0, -1.0, Double.NaN };
        for (double value : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setAggressiveness(value);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(Double.MAX_VALUE, instance.getAggressiveness(), 0.0);
        }
    }

    /**
     * Test of getConfidence method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testGetConfidence()
    {
        this.testSetConfidence();
    }

    /**
     * Test of setConfidence method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testSetConfidence()
    {
        final SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.LinearSoftMargin();
        assertEquals(SoftConfidenceWeighted.DEFAULT_CONFIDENCE,
            instance.getConfidence(), 0.0);

        final double[] goodValues = { 0.75, 0.501, 0.9, 0.999 };
        for (double value : goodValues)
        {
            instance.setConfidence(value);
            assertEquals(value, instance.getConfidence(), 0.0);
            assertEquals(UnivariateGaussian.CDF.Inverse.evaluate(
                value, 0.0, 1.0), instance.getPhi(), 0.0);
        }

        final double[] badValues = { 0.5, 1.0, 0.0, 0.25, -1.0, 2.0,
            Double.NaN };
        for (double value : badValues)
        {
            boolean exceptionThrown = false;
            try
            {
                instance.setConfidence(value);
            }
            catch (IllegalArgumentException e)
            {
                exceptionThrown = true;
            }
            finally
            {
                assertTrue(exceptionThrown);
            }
            assertEquals(0.999, instance.getConfidence(), 0.0);
        }
    }

    /**
     * Test of getPhi method, of class SoftConfidenceWeighted.
     */
    @Test
    public void testGetPhi()
    {
        // The inverse of the normal CDF is only accurate to about 1e-7.
        final SoftConfidenceWeighted instance =
            new SoftConfidenceWeighted.LinearSoftMargin();
        assertEquals(0.6744897501960817, instance.getPhi(), 1e-6);
        instance.setConfidence(0.9);
        assertEquals(1.2815515655446004, instance.getPhi(), 1e-6);
    }

}
