/*
 * File:            FactorizationMachinePairwiseStochasticGradientTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */


package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.collection.DefaultMultiCollection;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.math.MathUtil;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.util.NamedValue;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link FactorizationMachinePairwiseStochasticGradient}.
 * @author  Justin Basilico
 * @since   3.4.1
 */
public class FactorizationMachinePairwiseStochasticGradientTest
    extends Object
{
    protected Random random = new Random(846463);
    
    /**
     * Creates a new test.
     */
    public FactorizationMachinePairwiseStochasticGradientTest()
    {
        super();
    }

    /**
     * Test of constructors of class FactorizationMachinePairwiseStochasticGradient.
     */
    @Test
    public void testConstructors()
    {

        int factorCount = FactorizationMachinePairwiseStochasticGradient.DEFAULT_FACTOR_COUNT;
        double learningRate = FactorizationMachinePairwiseStochasticGradient.DEFAULT_LEARNING_RATE;
        double biasRegularization = FactorizationMachinePairwiseStochasticGradient.DEFAULT_BIAS_REGULARIZATION;
        double weightRegularization = FactorizationMachinePairwiseStochasticGradient.DEFAULT_WEIGHT_REGULARIZATION;
        double factorRegularization = FactorizationMachinePairwiseStochasticGradient.DEFAULT_FACTOR_REGULARIZATION;
        double seedScale = FactorizationMachinePairwiseStochasticGradient.DEFAULT_SEED_SCALE;
        int maxIterations = FactorizationMachinePairwiseStochasticGradient.DEFAULT_MAX_ITERATIONS;
        FactorizationMachinePairwiseStochasticGradient instance =
            new FactorizationMachinePairwiseStochasticGradient();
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
        Random random = this.random;
        instance = new FactorizationMachinePairwiseStochasticGradient(factorCount,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(-1, learningRate,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(factorCount, 0,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(factorCount, learningRate,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(factorCount, learningRate,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(factorCount, learningRate,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(factorCount, learningRate,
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
            instance = new FactorizationMachinePairwiseStochasticGradient(factorCount, learningRate,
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
    
    /**
     * Test of learn method, of class FactorizationMachinePairwiseStochasticGradient.
     */
    @Test
    public void testLearn()
    {
        int n = 400;
        int m = 5;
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
        final List<List<InputOutputPair<Vector, Double>>> trainData = new ArrayList<>(trainSize);
        final List<List<InputOutputPair<Vector, Double>>> testData = new ArrayList<>(testSize);
        
        for (int i = 0; i < totalSize; i++)
        {
            List<InputOutputPair<Vector, Double>> list = new ArrayList<>(m);
            double offset = this.random.nextGaussian() * 100.0;
            for (int j = 0; j < m; j++)
            {
                Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                    d, -10.0, 10.0, this.random);
                list.add(DefaultInputOutputPair.create(input, 
                        offset + actual.evaluateAsDouble(input)));
            }
            
            if (i < trainSize)
            {
                trainData.add(list);
            }
            else
            {
                testData.add(list);
            }
        }
        
        FactorizationMachinePairwiseStochasticGradient instance =
            new FactorizationMachinePairwiseStochasticGradient();
        instance.setFactorCount(k);
        instance.setSeedScale(0.2);
        instance.setBiasRegularization(0.0);
        instance.setWeightRegularization(0.0);
        instance.setFactorRegularization(0.1);
        // Products of two inputs can reach 100 on this scale.
        instance.setLearningRate(0.0005);
        instance.setMaxIterations(100);
        instance.setRandom(random);
        assertSame(random, instance.getRandom());
        
        final FactorizationMachine result =
            instance.learn(new DefaultMultiCollection<>(trainData));
        assertEquals(d, result.getInputDimensionality());
        assertEquals(k, result.getFactorCount());
        
        
        double fcp = fcp(testData, result);
        assertTrue(fcp >= 0.95);

    }
    
    public static double fcp(
        List<List<InputOutputPair<Vector, Double>>> testData,
        FactorizationMachine result)
    {
        int concordantPairs = 0;
        int pairs = 0;
        for (List<InputOutputPair<Vector, Double>> list : testData)
        {
            int listSize = list.size();
            double[] scores = new double[listSize];
            double[] labels = new double[listSize];
            for (int i = 0; i < listSize; i++)
            {
                scores[i] = result.evaluateAsDouble(list.get(i).getInput());
                labels[i] = list.get(i).getOutput();
            }
            
            for (int i = 0; i < listSize; i++)
            {
                for (int j = i + 1; i < listSize; i++)
                {
                    if ((labels[i] < labels[j]) == (scores[i] < scores[j]))
                    {
                        concordantPairs++;
                    }
                    pairs++;
                }
            }
        }
        return (double) concordantPairs / pairs;
    }
    /**
     * Test of learn method, of class FactorizationMachinePairwiseStochasticGradient.
     */
    @Test
    public void testLearnLinear()
    {
        int n = 400;
        int m = 5;
        int d = 5;
        int k = 0;
        FactorizationMachine actual = new FactorizationMachine(d, k);
        actual.setBias(this.random.nextGaussian() * 10.0);
        actual.setWeights(VectorFactory.getDenseDefault().createUniformRandom(d,
            -1.0, 1.0, this.random));
        int trainSize = n;
        int testSize = n;
        int totalSize = trainSize + testSize;
        final List<List<InputOutputPair<Vector, Double>>> trainData = new ArrayList<>(trainSize);
        final List<List<InputOutputPair<Vector, Double>>> testData = new ArrayList<>(testSize);
        
        for (int i = 0; i < totalSize; i++)
        {
            List<InputOutputPair<Vector, Double>> list = new ArrayList<>(m);
            double offset = this.random.nextGaussian() * 100.0;
            for (int j = 0; j < m; j++)
            {
                Vector input = VectorFactory.getDenseDefault().createUniformRandom(
                    d, -10.0, 10.0, this.random);
                list.add(DefaultInputOutputPair.create(input, 
                        offset + actual.evaluateAsDouble(input)));
            }
            
            if (i < trainSize)
            {
                trainData.add(list);
            }
            else
            {
                testData.add(list);
            }
        }
        
        FactorizationMachinePairwiseStochasticGradient instance =
            new FactorizationMachinePairwiseStochasticGradient();
        instance.setFactorCount(0);
        instance.setSeedScale(0.2);
        instance.setBiasRegularization(0.0);
        instance.setWeightRegularization(0.01);
        instance.setFactorRegularization(0);
        instance.setLearningRate(0.01);
        instance.setMaxIterations(100);
        instance.setRandom(random);
        assertSame(random, instance.getRandom());
        
        final FactorizationMachine result =
            instance.learn(new DefaultMultiCollection<>(trainData));
        assertEquals(d, result.getInputDimensionality());
        assertEquals(k, result.getFactorCount());
        
        
        double fcp = fcp(testData, result);
        assertTrue(fcp >= 0.95);

    }
    
    /** A list without a pair cannot produce an update. */
    @Test
    public void testEmptyList()
    {
        final FactorizationMachinePairwiseStochasticGradient learner =
            new FactorizationMachinePairwiseStochasticGradient();
        learner.setRandom(this.random);
        assertSame(this.random, learner.getRandom());
        assertFalse(learner.update(
            new ArrayList<InputOutputPair<Vector, Double>>()));
    }

    /** A badly misranked pair still has finite negative log likelihood. */
    @Test
    public void testLargeMargin()
    {
        final FactorizationMachinePairwiseStochasticGradient learner =
            new FactorizationMachinePairwiseStochasticGradient();
        learner.setFactorCount(0);
        learner.result = new FactorizationMachine(1, 0);
        learner.result.getWeights().set(0, -1000.0);
        final Vector positive = VectorFactory.getDefault().copyValues(1.0);
        final Vector negative = VectorFactory.getDefault().copyValues(0.0);
        final ArrayList<InputOutputPair<Vector, Double>> list =
            new ArrayList<>();
        list.add(DefaultInputOutputPair.create(positive, 1.0));
        list.add(DefaultInputOutputPair.create(negative, 0.0));
        learner.dataPerList = new ArrayList<>();
        learner.dataPerList.add(list);
        assertEquals(1000.0, learner.computeNegativeLogLikelihood(), 0.0);
        Collections.reverse(list);
        assertEquals(1000.0, learner.computeNegativeLogLikelihood(), 0.0);
        assertTrue(learner.update(positive, negative));
        assertEquals(1000.0, learner.getEstimatedError(), 0.0);
    }

    /** Compare one linear update to a central difference in every weight. */
    @Test
    public void testLinearGradientFiniteDifferences()
    {
        int d = 5;
        FactorizationMachinePairwiseStochasticGradient instance =
            new FactorizationMachinePairwiseStochasticGradient();
        instance.setFactorCount(0);
        instance.setSeedScale(0.2);
        instance.setBiasRegularization(0.0);
        instance.setWeightRegularization(0.0);
        instance.setFactorRegularization(0);
        instance.setLearningRate(1);
        instance.setMaxIterations(100);
        instance.setRandom(random);
        assertSame(random, instance.getRandom());
        
        VectorFactory<?> vectorFactory = VectorFactory.getDenseDefault();
        
        int checkCount = 100;
        for (int i = 0; i < checkCount; i++)
        {
            FactorizationMachine m = new FactorizationMachine(d, 0);
            m.setWeights(vectorFactory.createUniformRandom(
                d, -10.0, 10.0, this.random));
            instance.result = m;

            Vector positive = vectorFactory.createUniformRandom(
                d, -10.0, 10.0, this.random);
            Vector negative = vectorFactory.createUniformRandom(
                d, -10.0, 10.0, this.random);

            final FactorizationMachine before = m.clone();

            instance.update(positive, negative);
            final Vector gradient = before.weights.minus(m.weights);
            final double step = 1e-5;
            for (int index = 0; index < d; index++)
            {
                final double value = before.weights.get(index);
                before.weights.set(index, value + step);
                final double upper =
                    objectiveSingle(before, positive, negative);
                before.weights.set(index, value - step);
                final double lower =
                    objectiveSingle(before, positive, negative);
                before.weights.set(index, value);

                // Relative error is undefined for saturated predictions.
                assertEquals((upper - lower) / (2.0 * step),
                    gradient.get(index), 1e-8);
            }
        }
    }

    /** Computes the unregularized loss for one ordered pair. */
    private static double objectiveSingle(
        final FactorizationMachine fm,
        final Vector positive,
        final Vector negative)
    {
        return MathUtil.log1PlusExp(
            fm.evaluateAsDouble(negative) - fm.evaluateAsDouble(positive));
    }

    /**
     * Test of getPerformance method, of class FactorizationMachinePairwiseStochasticGradient.
     */
    @Test
    public void testGetPerformance()
    {
        FactorizationMachinePairwiseStochasticGradient instance =
            new FactorizationMachinePairwiseStochasticGradient();
        NamedValue<? extends Number> result = instance.getPerformance();
        assertEquals("objective", result.getName());
        assertEquals(0.0, result.getValue());
    }

    /**
     * Test of getLearningRate method, of class FactorizationMachinePairwiseStochasticGradient.
     */
    @Test
    public void testGetLearningRate()
    {
        this.testSetLearningRate();
    }

    /**
     * Test of setLearningRate method, of class FactorizationMachinePairwiseStochasticGradient.
     */
    @Test
    public void testSetLearningRate()
    {
        double learningRate = FactorizationMachinePairwiseStochasticGradient.DEFAULT_LEARNING_RATE;
        FactorizationMachinePairwiseStochasticGradient instance =
            new FactorizationMachinePairwiseStochasticGradient();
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
